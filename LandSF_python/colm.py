import random
import socket
import struct
import logging
import os
import time
from typing import Optional, Tuple
import sys
import xarray as xr
import torch
import torch.distributed as dist
import numpy as np
from functools import partial

from src.colm_utils import *
from src.config import parse_args
from src.trainer import Trainer
from src.model import GaussianDiffusion
from src.utils import broadcast_scalar_int, broadcast_numpy_float

p_is_master     = True
lat_coords      = None
lon_coords      = None
logger          = None
device          = None
nml_colm        = None
trainer         = None
sigma_obs       = 0.04
lon_global_ease = None
lat_global_ease = None
lon_region_ease = None
lat_region_ease = None
grid_region_ease_rel   = None
grid_region_ease_rel_rev = None


def colm_diffusion_assimilation(opt, year: int, month: int, day: int, hour: int, is_daily: bool,
                                f2p_ens: np.ndarray = None, f2p_mean: np.ndarray = None,
                                use_anomaly: bool = True):
    global nml_colm
    # Generate obs file path (ensemble data comes via f2p_ens)
    obs_file    = os.path.join(nml_colm["dir_obs"], f"SMAP_L2_SMP/processed/SMAP_L2_SM_P_{year:04d}_{month:02d}_{day:02d}_{hour:02d}.nc")
    sample_size = nml_colm['size_ens']

    if f2p_ens is None:
        raise ValueError("f2p_ens is required — provide via socket (run_da_client)")

    # use_anomaly=True (default): train on anomaly (x - model_clim), obs corrected
    #   by SMAP climatology, samples reconstructed by adding model_clim back.
    # use_anomaly=False: assimilate raw physical values directly — no
    #   climatology subtraction anywhere (model_clim returned as zeros).
    trainset, model_clim, raw_clip_bound = load_anomaly_sp_dataset_from_array(
        opt=opt,
        x_ensemble=f2p_ens,
        dir_obs=nml_colm["dir_obs"],
        month=month,
        day=day,
        lat_coords=lat_coords, lon_coords=lon_coords,
        is_daily=is_daily,
        logger=logger,
        sub_clim=use_anomaly,
    )

    mean_x   = trainset.mean_x.numpy()
    std_x    = trainset.std_x.numpy()
    mask_nan = trainset.mask_nan.numpy()
    clip_x0_bound  = float(max(abs(trainset.x0_normalized.numpy().max()), abs(trainset.x0_normalized.numpy().min())))
    logger.info(f"clip_x0_bound calculated from normalized anomalies: {clip_x0_bound:.4f}")

    if opt["phase"] == "train":
        trainer.train(trainset, persistent_workers=True)

    if opt["phase"] == "finetune":
        trainer.finetune(trainset, persistent_workers=True, finetune_epochs=opt["train"]["finetune_epochs"])

    obs = load_obs(obs_file, "soil_moisture", lat_coords, lon_coords, lat_global_ease, lon_global_ease, logger)

    # Capture raw obs bounds before climatology correction
    obs_valid = obs[~np.isnan(obs)]
    obs_raw_min, obs_raw_max = float(obs_valid.min()), float(obs_valid.max())

    # Load SMAP climatology and apply correction: obs_corrected = obs - obs_clim
    # (skipped when use_anomaly=False — obs stays in raw physical space)
    if use_anomaly:
        logger.info(f"SMAP climatology correction: loading SMAP climatology for month={month:02d}, day={day:02d}")
        obs_clim = load_obs_clim('SMAP', nml_colm["dir_obs"], month, day, lat_coords, lon_coords, is_daily, logger=logger)
        logger.info(f"SMAP climatology correction: obs before min={obs_raw_min:.4f}, max={obs_raw_max:.4f}, mean={obs_valid.mean():.4f}")
        obs = obs - obs_clim
        logger.info(f"SMAP climatology correction: obs after  min={obs[~np.isnan(obs)].min():.4f}, max={obs[~np.isnan(obs)].max():.4f}, mean={obs[~np.isnan(obs)].mean():.4f}")
    else:
        logger.info(f"Direct assimilation (use_anomaly=False): obs kept in physical space, min={obs_raw_min:.4f}, max={obs_raw_max:.4f}, mean={obs_valid.mean():.4f}")

    # Final clip bounds: common lower/upper bound of dataset and observation
    final_clip_min = min(raw_clip_bound[0], obs_raw_min)
    final_clip_max = max(raw_clip_bound[1], obs_raw_max)

    mask_obs_np  = ~np.isnan(obs)
    obs          = obs[mask_obs_np]
    mask_obs     = torch.tensor(mask_obs_np, dtype=torch.bool, device=device)           # [H_out, W_out]
    mask_x       = compute_mask_x_from_obs(mask_obs.float(), grid_region_ease_rel, lat_coords.size)  # [H_mod, W_mod]
    if p_is_master:
        print("mask_x shape = ", mask_x.shape)

    # Pure interpolation operator (no denormalization)
    operator_obs_partial = partial(operator_obs, mask_obs=mask_obs, obs_grid_rel=grid_region_ease_rel)
    x = {'y': torch.from_numpy(obs).float().unsqueeze(0).repeat(sample_size, 1, 1), 'x0': trainset.x0_normalized}

    x_samples = trainer.sampling(x, sample_size, operator=operator_obs_partial, sigma_obs=sigma_obs, x0_std=std_x, x0_mean=mean_x, mask_score=mask_x, da_time=opt['da_time'], clip_x0_bound=clip_x0_bound, max_batch_size=None)

    if p_is_master:
        x_samples = zscore_denorm(x_samples, mean_x, std_x)
        x0 = trainset.x0_denormalized.numpy()
        x_samples = np.where(mask_x.cpu().numpy()[np.newaxis,np.newaxis,:,:], x_samples, x0)
        x_samples += model_clim
        x_samples = x_samples.clip(final_clip_min, final_clip_max)
        x_samples = np.where(mask_x.cpu().numpy()[np.newaxis,np.newaxis,:,:], x_samples, -1e36)
        x_samples = np.where(mask_nan[np.newaxis,np.newaxis,:,:], -1e36, x_samples)
        logger.info(f"Post-processed samples: applied z-score denormalization, fill-value masking, and clipping to [{final_clip_min:.4f}, {final_clip_max:.4f}]")

    return x_samples


class MySocket:
    def __init__(self, p_is_master: bool, server_ip: str, server_port: int, socket_timeout: float, reconnect_interval: float, reconnect_attempts: int, logger: logging.Logger):
        self.p_is_master        = p_is_master
        self.server_ip          = server_ip
        self.server_port        = server_port
        self.socket_timeout     = socket_timeout
        self.reconnect_interval = reconnect_interval
        self.reconnect_attempts = reconnect_attempts
        self.logger             = logger
        self.client_socket      = None  # type: Optional[socket.socket]
        self.connected          = False   # connection status flag

        if self.p_is_master:
            self._connect_to_server()
        else:
            self._init_dummy_socket()

    def _connect_to_server(self):
        iattempt = 0
        while iattempt < self.reconnect_attempts:
            try:
                # Create a TCP socket
                self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # allow quick reuse of the socket
                self.client_socket.settimeout(self.socket_timeout)

                # Connect to Fortran server
                self.logger.info(f"Attempting to connect to Fortran server (attempt {iattempt+1}/{self.reconnect_attempts})...")
                self.client_socket.connect((self.server_ip, self.server_port))
                self.logger.info(f"Successfully connected to Fortran server at {self.server_ip}:{self.server_port}")
                self.connected = True
                break  # exit the loop if connection is successful
            except (ConnectionRefusedError, socket.timeout) as e:
                self.logger.warning(f"Connection attempt {iattempt+1} failed: {str(e)}")
                time.sleep(self.reconnect_interval)
                iattempt += 1
            except Exception as e:
                self.logger.error(f"Unexpected error during connection attempt {iattempt+1}: {str(e)}", exc_info=True)
                time.sleep(self.reconnect_interval)
                iattempt += 1

        if iattempt >= self.reconnect_attempts:
            self.logger.error(f"Failed to connect to Fortran server after {self.reconnect_attempts} attempts, exiting...")
            raise ConnectionError("Socket connection failed after max attempts")

    def _init_dummy_socket(self):
        self.client_socket = None  # dummy socket does not actually connect
        self.connected = False  # dummy socket is not actually connected

    def recv_all(self, size: int) -> Optional[bytes]:
        if not self.p_is_master or not self.connected or not self.client_socket:
            return None

        data = b""
        while len(data) < size:
            try:
                chunk = self.client_socket.recv(size - len(data))
                if not chunk:
                    self.logger.info("Connection closed by server while receiving data")
                    return b""
                data += chunk
            except socket.timeout:
                self.logger.error("Socket timeout while receiving data")
                return b""
            except Exception as e:
                self.logger.error(f"Error while receiving data: {str(e)}", exc_info=True)
                return b""
        return data

    def receive_bool(self) -> int:
        """Receive 1-byte boolean value from Fortran server."""
        if dist.is_initialized():
            dist.barrier()
        flag_data = self.recv_all(1)
        exit_signal = 0
        if self.p_is_master and not flag_data:
            self.logger.warning("Failed to receive bool from server, connection may be closed.")
            exit_signal = 1
        exit_signal = broadcast_scalar_int(exit_signal, device=device, src=0)
        if exit_signal == 1:
            self._exit_gracefully("incomplete bool data")
        flag = struct.unpack('B', flag_data)[0] if self.p_is_master else 0
        self.logger.info(f"Received bool from server: {flag} (1=process request, 0=exit)")
        flag = broadcast_scalar_int(flag, device=device, src=0)
        if dist.is_initialized():
            dist.barrier()
        return flag

    def recv_int(self) -> int:
        """Receive a 4-byte signed integer from Fortran server."""
        if dist.is_initialized():
            dist.barrier()
        data = self.recv_all(4)
        exit_signal = 0
        if self.p_is_master and not data:
            self.logger.warning("Failed to receive int from server, connection may be closed.")
            exit_signal = 1
        exit_signal = broadcast_scalar_int(exit_signal, device=device, src=0)
        if exit_signal == 1:
            self._exit_gracefully("incomplete int data")
        val = struct.unpack('i', data)[0] if self.p_is_master else 0
        val = broadcast_scalar_int(val, device=device, src=0)
        if dist.is_initialized():
            dist.barrier()
        return val

    def receive_timestamp(self) -> Tuple[int, int, int, int]:
        """Receive year/month/day/hour (4 x 4-byte ints) from Fortran server."""
        if dist.is_initialized():
            dist.barrier()
        year  = self.recv_all(4)
        month = self.recv_all(4)
        day   = self.recv_all(4)
        hour  = self.recv_all(4)
        exit_signal = 0
        if self.p_is_master and not (year and month and day and hour):
            self.logger.warning("Failed to receive complete date information.")
            exit_signal = 1
        exit_signal = broadcast_scalar_int(exit_signal, device=device, src=0)
        if exit_signal == 1:
            self._exit_gracefully("incomplete timestamp data")
        if self.p_is_master:
            year, month, day, hour = struct.unpack('iiii', year + month + day + hour)
        year  = broadcast_scalar_int(year , device=device, src=0)
        month = broadcast_scalar_int(month, device=device, src=0)
        day   = broadcast_scalar_int(day  , device=device, src=0)
        hour  = broadcast_scalar_int(hour , device=device, src=0)
        self.logger.info(f"Received date information: {year}-{month:02d}-{day:02d} {hour:02d}:00")
        if dist.is_initialized():
            dist.barrier()
        return year, month, day, hour

    def send_int(self, value: int) -> bool:
        """Send a single 4-byte integer to server."""
        if not self.p_is_master or not self.connected or not self.client_socket:
            return False
        try:
            self.client_socket.sendall(struct.pack('i', value))
            self.logger.info(f"Sent int to server: {value}")
            return True
        except socket.timeout:
            self.logger.error("Socket timeout while sending int")
            return False
        except Exception as e:
            self.logger.error(f"Error while sending int: {e}", exc_info=True)
            return False

    def recv_array(self, shape: Tuple[int, ...], dtype=np.float32) -> Optional[np.ndarray]:
        """Receive a numpy array from Fortran server. No header - caller knows the shape.

        Args:
            shape: tuple of ints, e.g. (H,) for 1D, (H, W) for 2D, (C, H, W) for 3D
            dtype: precision for deserialization. Defaults to float32 (4 bytes).
                   Use np.float64 if data was sent as real*8.

        Returns:
            numpy array with given shape, broadcast to all DDP ranks
        """
        exit_signal = 0

        if self.p_is_master:
            if self.connected and self.client_socket:
                num_bytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
                data = self.recv_all(num_bytes)
                if not data:
                    self.logger.warning("Failed to receive array from server.")
                    exit_signal = 1
                arr = np.frombuffer(data, dtype=dtype).reshape(shape, order='F') if exit_signal == 0 else np.empty(shape, dtype=dtype, order='F')
            else:
                arr = np.empty(shape, dtype=dtype, order='F')
        else:
            arr = np.empty(shape, dtype=dtype, order='F')

        exit_signal = broadcast_scalar_int(exit_signal, device=device, src=0)
        if exit_signal == 1:
            self._exit_gracefully("incomplete array data")

        if dist.is_initialized():
            arr = np.ascontiguousarray(arr)
            arr = broadcast_numpy_float(arr, device=device, src=0)
        self.logger.info(f"Received array shape={shape} dtype={dtype}")

        if dist.is_initialized():
            dist.barrier()

        return arr

    def send_array(self, data: np.ndarray, dtype=np.float32, order: str = 'C') -> bool:
        """Send a numpy array to server. No header - Fortran knows the shape.

        Args:
            data: numpy array of any shape (1D, 2D, or 3D)
            dtype: precision for serialization. Defaults to float32 (4 bytes).
                   Use np.float64 if Fortran expects real*8.
            order: memory order for serialization. 'C' for C-order (row-major),
                   'F' for Fortran-order (column-major).
        """
        if not self.p_is_master or not self.connected or not self.client_socket:
            return False
        data_serialized = data.astype(dtype, order=order)
        num_bytes = data_serialized.nbytes
        try:
            self.client_socket.sendall(data_serialized.tobytes(order=order))
            self.logger.info(f"Sent array shape={data.shape} dtype={dtype} order={order} ({num_bytes} bytes)")
            return True
        except socket.timeout:
            self.logger.error("Socket timeout while sending array")
            return False
        except Exception as e:
            self.logger.error(f"Error while sending array: {e}", exc_info=True)
            return False

    def _exit_gracefully(self, reason: str):
        """Common exit logic for connection/data errors."""
        self.logger.info(f"Exiting due to {reason}.")
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        sys.exit(1)

    def sendall(self, data: bytes) -> bool:
        if not self.p_is_master or not self.connected or not self.client_socket:
            return False

        try:
            self.client_socket.sendall(data)
            self.logger.info(f"Sent data to server (size={len(data)} bytes)")
            return True
        except socket.timeout:
            self.logger.error("Socket timeout while sending data")
            return False
        except Exception as e:
            self.logger.error(f"Error while sending data: {str(e)}", exc_info=True)
            return False

    def close(self):
        if self.client_socket:
            self.client_socket.close()
            self.logger.info("Client socket closed.")

        self.connected = False
        self.client_socket = None

def run_da_client(opt):
    global p_is_master, lat_coords, lon_coords, logger, device, nml_colm, trainer
    global lon_global_ease, lat_global_ease, lon_region_ease, lat_region_ease, grid_region_ease_rel, grid_region_ease_rel_rev

    model       = GaussianDiffusion(opt)
    trainer     = Trainer(model, opt)
    p_is_master = model.p_is_master
    device      = model.device

    prev_time_name = None  # track time point for optimizer reset

    nml_path_colm = opt["colm_nml"]["path_nml"]
    config_socket = opt["socket"]
    size_colm     = opt['model']['height_2d']

    logger     = init_logger(p_is_master)

    nml_colm   = read_colm_namelist(nml_path_colm, logger)
    lat_coords = np.linspace(nml_colm["lat_st"], nml_colm["lat_ed"], size_colm)
    lon_coords = np.linspace(nml_colm["lon_st"], nml_colm["lon_ed"], size_colm)
    lon_global_ease, lat_global_ease, lon_region_ease, lat_region_ease, grid_region_ease_rel, grid_region_ease_rel_rev = read_obs_grid(nml_colm["obs_grid_file"], lat_coords, lon_coords, device)

    # Initialize socket connection (only master process will actually connect, others will create dummy sockets)
    client = MySocket(
        p_is_master       = p_is_master,
        server_ip         = config_socket["server_ip"         ],
        server_port       = nml_colm     ["SERVER_PORT"       ],
        socket_timeout    = config_socket["socket_timeout"    ],
        reconnect_interval= config_socket["reconnect_interval"],
        reconnect_attempts= config_socket["reconnect_attempts"],
        logger            = logger
    )

    request_count = 0
    try:
        while True:
            request_count += 1
            logger.info(f"Processing request #{request_count}...")

            flag = client.receive_bool()

            if not flag:
                logger.info("Received end signal from server, exiting...")
                if dist.is_initialized():
                    dist.barrier()  # ensure all processes reach this point before exiting
                    dist.destroy_process_group()
                break  # exit the loop if connection is closed

            year, month, day, hour       = client.receive_timestamp()
            nlon   = client.recv_int()
            nlat   = client.recv_int()
            nlayer = client.recv_int()
            nens   = client.recv_int()
            logger.info(f"Received data dimensions: nlon={nlon}, nlat={nlat}, nlayer={nlayer}, nens={nens}")
            ens_data  = client.recv_array(shape=(nlon,nlat,nlayer,nens),dtype=np.float64)
            logger.info(f"Received ensemble data shape: {ens_data.shape}")
            mean_data = client.recv_array(shape=(nlon,nlat,nlayer     ),dtype=np.float64)
            logger.info(f"Received mean data shape: {mean_data.shape}")
            std_data  = client.recv_array(shape=(nlon,nlat,nlayer     ),dtype=np.float64)
            logger.info(f"Received std data shape: {std_data.shape}")
            opt["da_time"] = f"{year:04d}-{month:02d}-{day:02d}-{hour:02d}"

            # Replace fill values (-1e36) with -1e36 (mark out-of-range as missing)
            # ens and mean: soil moisture range [0, 1]; std: non-negative
            if ens_data  is not None: ens_data [(ens_data  < 0) | (ens_data  > 1)] = -1e36
            if mean_data is not None: mean_data[(mean_data < 0) | (mean_data > 1)] = -1e36
            if std_data  is not None: std_data [ std_data  < 0] = -1e36

            # Convert Fortran order to C order (shape: nlon×nlat×nlayer×nens -> nens×nlayer×nlat×nlon)
            ens_data_c  = np.transpose(ens_data , (3, 2, 1, 0)).copy()
            mean_data_c = np.transpose(mean_data, (   2, 1, 0)).copy()
            std_data_c  = np.transpose(std_data , (   2, 1, 0)).copy()

            # Reset optimizer when starting a new time point
            if prev_time_name is not None:
                opt["phase"] = "finetune"
                finetune_lr = opt['train'].get('finetune_lr', opt['train']['lr'])
                finetune_epochs = opt['train'].get('finetune_epochs', opt['train']['epochs'])
                trainer.model.reset_optimizer(lr=finetune_lr, schedule_epochs=finetune_epochs)
                logger.info(f"Reset optimizer state, lr={trainer.model.optimizer.param_groups[0]['lr']:.2e}")

            prev_time_name = opt["da_time"]

            x_samples = colm_diffusion_assimilation(opt, year, month, day, hour, is_daily=True,
                f2p_ens=ens_data_c, f2p_mean=mean_data_c)

            # x_samples on master: (nens, nlayer, nlat, nlon) → (nlon, nlat, nlayer, nens) Fortran-order
            # Non-master ranks get None from trainer.sampling(), skip send
            if p_is_master:
                samples_f = np.asfortranarray(np.transpose(x_samples, (3, 2, 1, 0)))
                client.send_array(samples_f, dtype=np.float64, order='F')
                logger.info(f"Sent processed samples back to server, shape={samples_f.shape}, dtype=float64, order=Fortran")

            client.sendall(struct.pack('B', 1))
            logger.info(f"Sent acknowledgment to server")

    except socket.timeout:
        logger.error(f"Socket timeout occurred after {config_socket['socket_timeout']} seconds of inactivity, exiting...")
    except Exception as e:
        logger.error(f"Error during communication: {str(e)}", exc_info=True)
    finally:
        if p_is_master:
            trainer.report_timing()
        if client:
            client.close()
        if dist.is_initialized():
            dist.destroy_process_group()
        logger.info("Client shutdown complete.")

if __name__ == "__main__":
    run_da_client(parse_args())
