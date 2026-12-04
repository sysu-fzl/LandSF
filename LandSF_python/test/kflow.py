import os
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["JAX_CUDA_DEVICE_COUNT"] = "0"

import jax
import abc
import jax.numpy as jnp
import jax.random as rng
try:
    import jax_cfd.base as cfd
except:
    pass

from typing import *
from torch import Size, Tensor
import math
import random

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import numpy
from numpy.typing import ArrayLike

import torch
import torch.multiprocessing as mp
mp.set_start_method('spawn', force=True)

import matplotlib.pyplot as plt
import torch.distributed as dist

from src.model import GaussianDiffusion
from src.trainer import Trainer
from src.config import parse_args
from src.utils import broadcast_numpy_float
import seaborn
from PIL import Image, ImageDraw, ImageFont, ImageOps
from functools import partial

# ============================================================================
# Kolmogorov Model for Data Assimilation
# ============================================================================

class MarkovChain(abc.ABC):
    r"""Abstract first-order time-invariant Markov chain class

    Wikipedia:
        https://wikipedia.org/wiki/Markov_chain
        https://wikipedia.org/wiki/Time-invariant_system
    """

    @abc.abstractmethod
    def prior(self, shape: Size, rng: np.random.Generator) -> numpy.array:
        r"""x_0 ~ p(x_0)"""
        pass

    @abc.abstractmethod
    def transition(self, x: numpy.array, sigma_SDE: float, rng: np.random.Generator) -> numpy.array:
        r"""x_i ~ p(x_i | x_{i-1})"""
        pass

    def trajectory(self, x: numpy.array, length: int, last: bool = False, rng=None) -> numpy.array:
        r"""(x_1, ..., x_n) ~ \prod_i p(x_i | x_{i-1})"""
        if last:
            for _ in range(length):
                x = self.transition(x) if rng is None else self.transition(x, rng)
            return x
        else:
            X = []
            for _ in range(length):
                x = self.transition(x) if rng is None else self.transition(x, rng)
                X.append(x)
            return numpy.stack(X)

class KolmogorovFlow(MarkovChain):
    r"""2-D fluid dynamics with Kolmogorov forcing

    Wikipedia:
        https://wikipedia.org/wiki/Navier-Stokes_equations
    """
    def __init__(self, size: int = 256, dt: float = 0.01, reynolds: int = 1e3,):
        super().__init__()
        grid = cfd.grids.Grid(shape=(size, size), domain=((0, 2 * math.pi), (0, 2 * math.pi)),)
        bc = cfd.boundaries.periodic_boundary_conditions(2)
        forcing = cfd.forcings.simple_turbulence_forcing(
            grid=grid, constant_magnitude=1.0, constant_wavenumber=4.0,
            linear_coefficient=-0.1, forcing_type="kolmogorov",)
        dt_min = cfd.equations.stable_time_step(
            grid=grid, max_velocity=5.0, max_courant_number=0.5, viscosity=1 / reynolds,)
        if dt_min > dt:
            steps = 1
        else:
            steps = math.ceil(dt / dt_min)
        step = cfd.funcutils.repeated(
            f=cfd.equations.semi_implicit_navier_stokes(
                grid=grid, forcing=forcing, dt=dt / steps,
                density=1.0, viscosity=1 / reynolds,), steps=steps,)

        def prior(key: jax.random.PRNGKey) -> jax.Array:
            u, v = cfd.initial_conditions.filtered_velocity_field(
                key, grid=grid, maximum_velocity=3.0, peak_wavenumber=4.0,)
            return jnp.stack((u.data, v.data))

        def transition(uv: jax.Array) -> jax.Array:
            u, v = cfd.initial_conditions.wrap_variables(
                var=tuple(uv), grid=grid, bcs=(bc, bc),)
            u, v = step((u, v))
            return jnp.stack((u.data, v.data))

        self._prior      = jax.jit(jnp.vectorize(prior, signature="(K)->(C,H,W)"))
        self._transition = jax.jit(jnp.vectorize(transition, signature="(C,H,W)->(C,H,W)"))
        self.size        = size

    def prior(self, shape: Size = (), rng: np.random.Generator = np.random.default_rng(1)) -> np.ndarray:
        key_base = jax.random.PRNGKey(rng.integers(0, 2**30))
        keys     = jax.random.split(key_base, Size(shape).numel())
        keys     = keys.reshape(*shape, -1)
        x        = self._prior(keys)
        return np.asarray(x)

    def transition(self, x: np.ndarray, sigma_SDE: float = 0.0, rng: np.random.Generator = None) -> np.ndarray:
        x_jax   = jax.device_put(x)
        x_trans = self._transition(x_jax)
        x_np    = np.asarray(x_trans).copy()

        if rng is not None and sigma_SDE > 0:
            noise = rng.standard_normal(x_trans.shape) * sigma_SDE
            x_np += noise

        return x_np

    @staticmethod
    def upsample(x: np.ndarray, r: int = 2, mode: str = "bilinear") -> np.ndarray:
        x = torch.tensor(x)
        *batch, h, w = x.shape
        x = x.reshape(-1, 1, h, w)
        x = torch.nn.functional.pad(x, pad=(1,1,1,1), mode="circular")
        x = torch.nn.functional.interpolate(x, scale_factor=(r,r), mode=mode)
        x = x[..., r:-r, r:-r]
        x = x.reshape(*batch, r*h, r*w)
        return x.numpy()

def vorticity(x: np.ndarray) -> np.ndarray:
    x   = torch.from_numpy(x).float()
    *batch, _, h, w = x.shape
    y   = x.reshape(-1, 2, h, w)
    y   = torch.nn.functional.pad(y, pad=(1, 1, 1, 1), mode='circular')
    du, = torch.gradient(y[:, 0], dim=-1)
    dv, = torch.gradient(y[:, 1], dim=-2)
    y   = du - dv
    y   = y[:, 1:-1, 1:-1]
    y   = y.reshape(*batch, h, w)
    return y.numpy()

def operator_identity(x: torch.Tensor) -> torch.Tensor:
    return x

def make_chain(model_size: int=256, dt: float=0.2, reynolds: int=1000) -> MarkovChain:
    return KolmogorovFlow(size=model_size, dt=dt, reynolds=reynolds)

def get_traj(model_size, reynolds: int=1000, total_steps:int=128, spinup_steps: int=30, **kwargs):
    sigma_obs = kwargs.get("sigma_obs", 0.5             )
    operator  = kwargs.get("operator", operator_identity)
    sigma_SDE = kwargs.get("sigma_SDE", 0.0             )

    x0_true   = chain.prior(rng=rng_np)
    x_true    = [x0_true]

    for istep in range(total_steps+spinup_steps-1):
        x0_true = chain.transition(x0_true, sigma_SDE, rng_np)
        x_true.append(x0_true)

    x_true  = np.stack(x_true, axis=0)[spinup_steps:, :]
    y_true  = operator(torch.from_numpy(x_true).float()).numpy()
    y_noise = y_true + rng_np.standard_normal(y_true.shape) * sigma_obs

    return x_true, y_noise

# ============================================================================
# data for normalize && denormalize
# ============================================================================

def zscore_norm(data, mean_vals, std_vals, clip=None):
    std_vals  = np.maximum(std_vals, 1e-4)
    norm_data = (data - mean_vals) / std_vals
    if clip is not None:
        norm_data = np.clip(norm_data, -clip, clip)
    return norm_data

def zscore_denorm(norm_data, mean_vals, std_vals):
    std_vals  = np.maximum(std_vals, 1e-4)
    orig_data = norm_data * std_vals + mean_vals
    return orig_data

def get_zscore_stats_per_feature(data):
    mean_vals = np.mean(data, axis=0, keepdims=True)
    std_vals  = np.std (data, axis=0, keepdims=True)
    return mean_vals, std_vals

# ============================================================================
# EnKF
# ============================================================================
def ETKF(model_size,
         steps,
         sample_size,
         y_noise,
         x0_noise,
         sigma_obs=0.5,
         obser_interval=1,
         save_path="./data/kflow_enkf.npy",
         x_true=None,
         inflation=True,
         **kwargs):
    """
    Ensemble Kalman Filter for Kolmogorov flow data assimilation.

    Args:
        model_size: Kolmogorov flow model size (e.g., 32 for 32x32 grid)
        steps: Number of assimilation steps
        sample_size: Ensemble size (number of ensemble members)
        y_noise: Observations [steps+1, 2, model_size, model_size] (includes initial observation)
        x0_noise: Initial ensemble [sample_size, 2, model_size, model_size]
        sigma_obs: Observation error std
        obser_interval: Assimilation interval (default 1 = every step)

    Returns:
        xa: Analysis ensemble mean [steps, 2, model_size, model_size]
    """
    num_elements = 2 * model_size * model_size

    xa     = []
    xf_ens = x0_noise.copy()
    K = sample_size
    # default inflation factor: used on non-assimilation steps (and reported
    # in the per-step print below); overwritten inside the assimilation branch
    delta = 1.0

    xf_ens_arr = np.zeros((steps, sample_size, 2, model_size, model_size))
    y_obs_arr  = np.zeros((steps,) + y_noise.shape[1:])  # match obs space (operator may coarsen)
    xa_arr     = np.zeros((steps, sample_size, 2, model_size, model_size))

    for n in range(steps):
        print(f"="*40 + f" EnKF step: {n} " + "="*40)
        # same assimilation schedule as DiffusionFilter.run
        do_assimilate = (n % obser_interval == 0)
        if do_assimilate:
            yf_ens  = operator(torch.from_numpy(xf_ens)).numpy()
            xf_mean = np.mean(xf_ens, axis=0)
            yf_mean = np.mean(yf_ens, axis=0)

            # forecast perturbations
            Xf = xf_ens - xf_mean[None, :, :, :]
            Yf = yf_ens - yf_mean[None, :, :, :]

            # compute R_inv (needed for both inflation and ensemble transform)
            R_inv = np.eye(yf_ens.shape[1]*yf_ens.shape[2]*yf_ens.shape[3]) / (sigma_obs ** 2)

            # compute delta (adaptive inflation)
            if inflation:
                innov          = (y_noise[n] - yf_mean).flatten()
                innov_R2       = innov @ R_inv @ innov     # innov_R2 = \tilde{d}^T \tilde{d}, \tilde{d} = R^{-1/2} (y_obs - H x_f_mean) = R^{-1/2} innov
                Yf_raw_flat    = Yf.reshape(K, -1)
                Pf_yy          = (Yf_raw_flat.T @ Yf_raw_flat) / (K - 1)
                trace_HBH_Rinv = np.trace(Pf_yy @ R_inv)
                Nobs           = len(innov)
                sigma2_bar     = trace_HBH_Rinv / Nobs
                delta          = np.sqrt(max((innov_R2 / Nobs - 1) / sigma2_bar, 0.1))
                # delta          = np.clip(delta, 0.7, 2.0)

                # allly inflate perturbations by delta
                Xf = Xf * delta
                Yf = Yf * delta
            else:
                delta = 1.0

            # ensemble transform (ETKF)
            Zf = Xf.reshape(K, -1) / np.sqrt(K - 1)   # [K, dim_state]
            HZ = Yf.reshape(K, -1) / np.sqrt(K - 1)   # [K, dim_obs]
            A  = HZ @ R_inv @ HZ.T                    # [K, K]
            eigvals, eigvecs = np.linalg.eigh(A)
            T       = eigvecs @ np.diag(1.0 / np.sqrt(1.0 + eigvals)) @ eigvecs.T  # [K, K]
            Xf_mat  = Xf.reshape(K, -1).T
            Xa_mat  = Xf_mat @ T
            Xa_pert = Xa_mat.T.reshape(K, *Xf.shape[1:]) # [K, ...]

            # update mean (Kalman gain)
            Pf_Ht = (Zf.T @ HZ)
            R_mat = np.eye(HZ.shape[1]) * sigma_obs**2
            P_yy = HZ.T @ HZ + R_mat
            K_gain = Pf_Ht @ np.linalg.inv(P_yy)

            # update mean
            innov_full = y_noise[n] - yf_mean
            xa_mean = xf_mean + (K_gain @ innov_full.flatten()).reshape(*xf_mean.shape)

            new_ens     = np.zeros_like(xf_ens)
            new_ens     = xa_mean[None, ...] + Xa_pert
            xa_ens      = new_ens

        else:
            xa_ens       = xf_ens.copy()

        xa_mean          = np.nanmean(xa_ens, axis=0)
        xa.append(xa_mean)

        if x_true is not None:
            diff = xa_mean - x_true[n]
            rmse = np.sqrt(np.mean(diff ** 2))
            print(f"step {n:3d}, rmse = {rmse:.4f}, delta = {delta:.4f}")

        xf_ens_arr[n] = xf_ens
        y_obs_arr [n] = y_noise[n]
        xa_arr    [n] = xa_ens

        if n < steps - 1:
            xf_ens = np.zeros_like(xa_ens)
            for i in range(sample_size):
                xf_ens[i] = chain.transition(xa_ens[i])

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, {
        'xf_ens'     : xf_ens_arr,
        'y_obs'      : y_obs_arr ,
        'x_true'     : x_true    ,
        'xa_samples' : xa_arr    ,
    })

    xa = np.stack(xa, axis=0)


# ============================================================================
# Diffusion Filtering
# ============================================================================
class DiffusionFilter:
    """Diffusion-based filter for Kolmogorov flow data assimilation."""

    def __init__(self, trainer, chain, operator, model_size, sample_size,
                 p_is_master, local_rank, device, opt):
        self.trainer      = trainer
        self.model        = trainer.model
        self.chain        = chain
        self.operator     = operator
        self.model_size   = model_size
        self.sample_size  = sample_size
        self.p_is_master  = p_is_master
        self.local_rank   = local_rank
        self.device       = device
        self.opt          = opt
        self.inverse_method = opt["sample"]["inverse_method"].replace("p(x|y):", "")
        self.x_noise_mean = None
        self.x_noise_std  = None

    def _update_norm_stats(self, xf_ens):
        self.x_noise_mean, self.x_noise_std = get_zscore_stats_per_feature(xf_ens)

    def _prepare_sampling_input(self, xf_ens, y_obs):
        xf_norm = zscore_norm(xf_ens, self.x_noise_mean, self.x_noise_std)
        return {
            'y' : torch.from_numpy(y_obs).float().unsqueeze(0).repeat(self.sample_size, 1, 1, 1) if y_obs is not None else None,
            'x0': torch.from_numpy(xf_norm).float()
        }

    def analysis(self, xf_ens, y_obs, sigma_obs):
        x = self._prepare_sampling_input(xf_ens, y_obs)
        xa_samples = self.trainer.sampling(
            x, self.sample_size, operator=self.operator, sigma_obs=sigma_obs,
            x0_mean=self.x_noise_mean, x0_std=self.x_noise_std
        )
        if not self.p_is_master:
            return None
        return zscore_denorm(xa_samples, self.x_noise_mean, self.x_noise_std)

    def predict(self, xa_samples):
        xf_ens = np.stack([self.chain.transition(xa_samples[i]) for i in range(self.sample_size)])
        return xf_ens

    def run(self, x0_noise, y_noise, sigma_obs, x_true=None,
            obser_interval=1, save_path="./data/kflow_diff.npy"):
        xf_ens  = x0_noise.copy()
        steps   = len(y_noise)
        xa_list = []

        xf_ens_arr = np.zeros((steps, self.sample_size, 2, self.model_size, self.model_size))
        y_obs_arr  = np.zeros((steps,) + y_noise.shape[1:])  # match obs space (operator may coarsen)
        xa_arr     = np.zeros((steps, self.sample_size, 2, self.model_size, self.model_size))

        first_assim_done = False  # full train on the first assimilation step only
        for n in range(steps):
            if self.p_is_master:
                print("="*40 + f" step: {n} " + "="*40)

            # Assimilation times: every obser_interval step.
            do_assimilate = (n % obser_interval == 0)
            if do_assimilate:
                self._update_norm_stats(xf_ens)
                xf_norm = zscore_norm(xf_ens, self.x_noise_mean, self.x_noise_std)

                if not first_assim_done:
                    self.trainer.train({'x0': torch.from_numpy(xf_norm).float()}, persistent_workers=True)
                    first_assim_done = True
                else:
                    finetune_lr     = self.opt['train'].get('finetune_lr'    , self.opt['train']['lr']    )
                    finetune_epochs = self.opt['train'].get('finetune_epochs', self.opt['train']['epochs'])
                    self.model.reset_optimizer(lr=finetune_lr, schedule_epochs=finetune_epochs)
                    self.trainer.finetune(
                        {'x0': torch.from_numpy(xf_norm).float()},
                        finetune_epochs=finetune_epochs, persistent_workers=True
                    )
                xa_samples = self.analysis(xf_ens, y_noise[n], sigma_obs)
            else:
                xa_samples = xf_ens.copy()

            # broadcast xa_samples from master to all ranks (for predict / save)
            if dist.is_initialized():
                xa_samples = broadcast_numpy_float(xa_samples, src=0, device=self.device)

            # clamp analysis members into the value range spanned by the
            # forecast ensemble AND the observation (per channel), so a single
            # outlier member cannot blow up the CFD integration, while the
            # observation keeps the window from being too tight. Only applied
            # for DPS: outlier members only appear in DPS sampling; MMPS
            # members stay within the forecast range by construction. Only used
            # when the observation lives in the state space (e.g. identity op).
            if self.inverse_method == "dps" and y_noise[n].shape == xf_ens.shape[1:]:
                stack = np.concatenate([xf_ens, y_noise[n][None]], axis=0)
                x_min = np.nanmin(stack, axis=0)
                x_max = np.nanmax(stack, axis=0)
                if do_assimilate and self.p_is_master:
                    out_mask = (xa_samples < x_min) | (xa_samples > x_max)
                    n_out = int(out_mask.any(axis=(1, 2, 3)).sum())
                    if n_out:
                        lo = float(np.nanmin(xa_samples - x_min))
                        hi = float(np.nanmax(xa_samples - x_max))
                        print(f"[Clamp] step {n:3d}: {n_out}/{self.sample_size} members exceeded "
                              f"forecast∪obs range, excess [{lo:.3f}, {hi:.3f}]")
                xa_samples = np.clip(xa_samples, x_min, x_max)

            # save forecast (before predict overwrites it) and analysis
            xf_ens_arr[n] = xf_ens.copy()
            y_obs_arr[n]  = y_noise[n]
            xa_arr[n]     = xa_samples

            if self.p_is_master:
                xa_mean = np.mean(xa_samples, axis=0)
                xa_list.append(xa_mean)
                xf_ens  = self.predict(xa_samples)

                if x_true is not None:
                    diff = xa_mean - x_true[n]
                    rmse = np.sqrt(np.mean(diff ** 2))
                    print(f"step {n:3d}  rmse = {rmse:.4f}")

            # broadcast xf_ens after predict (for next step)
            if dist.is_initialized():
                xf_ens  = broadcast_numpy_float(xf_ens, src=0, device=self.device)

        if self.p_is_master:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            np.save(save_path, {
                'xf_ens'     : xf_ens_arr,
                'y_obs'      : y_obs_arr,
                'x_true'     : x_true,
                'xa_samples' : xa_arr,
            })
            self.trainer.report_timing()

# ============================================================================
# plot image
# ============================================================================

def vorticity2rgb( w: ArrayLike, vmin: float = -1.25, vmax: float = 1.25,
                   cmap: str = 'icefire', power: float = 0.8,) -> ArrayLike:
    """Map field values to RGB.

    ``power`` is the enhancement exponent on sign-normalized values (1.0 =
    linear — used for difference/error fields where the raw magnitude must
    stay faithful); ``cmap`` is a seaborn (e.g. 'icefire') or matplotlib
    (e.g. 'RdBu') colormap name.
    """
    w = np.asarray(w)
    w = (w - vmin) / (vmax - vmin)
    w = 2 * w - 1
    if power != 1.0:
        w = np.sign(w) * np.abs(w) ** power
    w = (w + 1) / 2
    cm = getattr(seaborn.cm, cmap, None)  # seaborn cmaps are matplotlib callables
    if cm is None:
        cm = plt.get_cmap(cmap)
    w = cm(w)
    w = 256 * w[..., :3]
    w = w.astype(np.uint8)

    return w

def _colorbar_strip(vmin: float, vmax: float, height: int, width: int = 14,
                    ticks: ArrayLike = None, **rgb_kwargs) -> Image.Image:
    """Compact vertical colorbar strip for draw(), same cmap as vorticity2rgb.

    Top = vmax, bottom = vmin (reads naturally for the panels above it).
    ``rgb_kwargs`` (cmap/power) are forwarded to vorticity2rgb.
    """
    if ticks is None:
        ticks = np.linspace(vmin, vmax, 5)
    vals = np.linspace(vmax, vmin, height)
    # (H, 1, 3): PIL's RGB fromarray needs a 2-D pixel grid, not a bare column
    bar = Image.fromarray(
        vorticity2rgb(vals, vmin=vmin, vmax=vmax, **rgb_kwargs)[:, np.newaxis], 'RGB')
    bar = bar.resize((width, height))

    font = ImageFont.load_default(size=9)
    # vertical breathing room so the first/last tick labels are not clipped
    pad = 6
    tick_label_w = int(max(font.getlength(f"{v:.2f}") for v in ticks)) + 10
    canvas = Image.new('RGB', (width + 3 + tick_label_w, height + 2 * pad), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    canvas.paste(bar, (0, pad))
    for v in ticks:
        y = int((vmax - v) / (vmax - vmin) * (height - 1)) + pad
        d.line([(width + 3, y), (width + 7, y)], fill='black')
        d.text((width + 9, y - 5), f"{v:.2f}", fill='black', font=font)
    return canvas


def _wrap_text(d: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont,
               max_width: int) -> list:
    """Greedy word-wrap of text into lines no wider than max_width."""
    lines, cur = [], ''
    for word in text.split():
        cand = f"{cur} {word}".strip()
        if d.textlength(cand, font=font) <= max_width:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def draw(w: ArrayLike, mask: ArrayLike = None, pad: int = 4, zoom: int = 1,
         colorbar: bool = False, cbar_ticks: ArrayLike = None,
         with_rmse: bool = False,
         **kwargs) -> Image.Image:
    """
    Visualize Kolmogorov flow data as an image.

    Args:
        w: Vorticity data, shaped [2, size, size] or [M, N, H, W].
        mask: Optional boolean mask array for highlighting regions.
        pad: Padding pixels between subplots.
        zoom: Image scaling factor.
        colorbar: Append a vertical colorbar strip to the right of the image.
        cbar_ticks: Tick values on the colorbar (default: 5 even ticks).
        with_rmse: Append "RMSE=..." above each panel, computed as
            sqrt(mean(field^2)) of the shown field — drawn in black on a
            white title bar above each panel.
        **kwargs: Additional parameters for vorticity2rgb (vmin/vmax).

    Returns:
        PIL.Image.Image: Generated image.
    """
    w_in = np.asarray(w)
    w = vorticity2rgb(w, **kwargs)
    w = np.expand_dims(w, axis=tuple(range(5 - w.ndim)))
    M, N, H, W, _ = w.shape
    mask = np.expand_dims(mask, axis=tuple(range(4 - mask.ndim))) if mask is not None else None

    canvas_size = (N * (W + pad) + pad, M * (H + pad) + pad)
    img = Image.new('RGB', canvas_size, color=(255, 255, 255))

    for i in range(M):
        for j in range(N):
            offset = (j * (W + pad) + pad, i * (H + pad) + pad)
            img.paste(Image.fromarray(w[i, j]), offset)
            if mask is not None:
                img.paste(Image.new('L', (W, H), 240), offset, Image.fromarray(~mask[i, j]))

    img = img.resize((img.width * zoom, img.height * zoom), resample=0) if zoom > 1 else img

    # panel titles: one white title bar per panel row, black centred text
    # (wrapped to fit the panel width, shrunk to fit), drawn after zoom so the
    # text stays crisp.
    panel_labels = None
    if with_rmse:
        # RMSE of the shown field per panel (no serial tag any more)
        rmse = np.sqrt((w_in**2).reshape(M * N, -1).mean(axis=1))
        panel_labels = [f"RMSE={rmse[i]:.3f}" for i in range(M * N)]

    if panel_labels is not None:
        # title bars: one white strip above each panel with black centred
        # text (no stroke — vector font on flat white reads sharpest).
        font  = ImageFont.load_default(size=12)
        probe = ImageDraw.Draw(Image.new('RGB', (1, 1)))
        lines_per_label = [_wrap_text(probe, text, font, W * zoom) for text in panel_labels]
        line_h  = 14
        n_lines = max(len(lines) for lines in lines_per_label)
        bar_h   = n_lines * line_h + 8
        Wz, Hz, padz = W * zoom, H * zoom, pad * zoom
        # rebuild the canvas with one title bar per panel row
        canvas = Image.new('RGB', (img.width, M * (Hz + padz + bar_h) + padz), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        for i in range(M):
            row_y = i * (Hz + padz + bar_h) + padz
            for j in range(N):
                x0 = j * (Wz + padz) + padz
                src_y = i * (Hz + padz) + padz
                canvas.paste(img.crop((x0, src_y, x0 + Wz, src_y + Hz)), (x0, row_y + bar_h))
                lines = lines_per_label[i * N + j]
                y = row_y + (bar_h - len(lines) * line_h) / 2
                for ln in lines:
                    d.text((x0 + (Wz - d.textlength(ln, font=font)) / 2, y), ln, font=font, fill='black')
                    y += line_h
        img = canvas

    if colorbar:
        rgb_kwargs = {k: kwargs[k] for k in ('cmap', 'power') if k in kwargs}
        strip  = _colorbar_strip(kwargs.get('vmin', -1.25), kwargs.get('vmax', 1.25), height=min(img.height, 100), ticks=cbar_ticks, **rgb_kwargs)
        canvas = Image.new('RGB', (img.width + 8 + strip.width, max(img.height, strip.height)), (255, 255, 255))
        canvas.paste(img, (0, (canvas.height - img.height) // 2))
        canvas.paste(strip, (img.width + 8, (canvas.height - strip.height) // 2))
        img    = canvas

    return img


def plot_kflow_rmse(data_dir,
                    model_size: int = 32,
                    obs_interval: int = 1,
                    save_path: str = "./rmse.png",
                    etkf_comparison: bool = True):
    """
    Plot RMSE comparison for Kolmogorov Flow data assimilation.

    Args:
        data_dir: Directory containing .npy files
        model_size: Kolmogorov flow model size
        obs_interval: Assimilation interval (markers shown only at assimilation steps)
        save_path: Path to save the RMSE comparison plot
        etkf_comparison: If True, load both kflow_enkf.npy (inflated) and
                         kflow_enkf_no_inflate.npy and plot both lines.

    Legend shows one curve per method with its time-averaged RMSE, e.g.
    'B24 (avg rmse = 0.312)' — ETKF, ETKF-Inf, B24, LandSF, ordered best
    performance first (lowest time-averaged RMSE).

    Files expected (a missing file raises FileNotFoundError):
        {data_dir}/kflow_enkf_{model_size}.npy               (ETKF with inflation, always)
        {data_dir}/kflow_enkf_{model_size}_no_inflate.npy    (ETKF without inflation, if etkf_comparison=True)
        {data_dir}/kflow_diff_{model_size}_mmps_sdedit.npy   (MMPS → 'LandSF', fixed x_t_init = sdedit)
        {data_dir}/kflow_diff_{model_size}_dps_noise.npy     (DPS → 'B24', fixed x_t_init = noise)
    """

    methods    = {}
    colors     = {}
    linestyles = {}
    markers    = {}

    # --- one curve per method (paper-style legend); x_t_init is fixed —
    # B24 = noise, LandSF = sdedit.
    # method told apart by hue: MMPS = blue, DPS = red-orange, ETKF = gray
    # (ColorBrewer RdBu, same language as the RdBu_r error maps)
    dps_data = np.load(f"{data_dir}/kflow_diff_{model_size}_dps_noise.npy", allow_pickle=True).item()
    methods["B24"]     = np.nanmean(dps_data['xa_samples'], axis=1)
    colors["B24"]      = "#d6604d"
    linestyles["B24"]  = "--"
    markers["B24"]     = "^"

    mmps_data = np.load(f"{data_dir}/kflow_diff_{model_size}_mmps_sdedit.npy", allow_pickle=True).item()
    methods["LandSF"]     = np.nanmean(mmps_data['xa_samples'], axis=1)
    colors["LandSF"]      = "#2166ac"
    linestyles["LandSF"]  = "-"
    markers["LandSF"]     = "s"

    etkf_data = np.load(f"{data_dir}/kflow_enkf_{model_size}.npy", allow_pickle=True).item()
    x_true    = etkf_data['x_true']   # every scheme stores it; take it from ETKF
    methods["ETKF-Inf"]    = np.nanmean(etkf_data['xa_samples'], axis=1)
    colors["ETKF-Inf"]     = "black"
    linestyles["ETKF-Inf"] = "-"

    markers["ETKF-Inf"]    = "o"
    if etkf_comparison:
        noinf_data = np.load(f"{data_dir}/kflow_enkf_{model_size}_no_inflate.npy", allow_pickle=True).item()
        methods["ETKF"]    = np.nanmean(noinf_data['xa_samples'], axis=1)
        colors["ETKF"]     = "dimgray"
        linestyles["ETKF"] = ":"
        markers["ETKF"]    = "o"

    plot_config = {
        "figsize": (10, 8),
        "label_fontsize": 14,
        "legend_fontsize": 11,
        "tick_fontsize": 12,
        "linewidth": 3,
        "line_alpha": 0.75,   # curves often overlap; transparency keeps both visible
    }

    rmse_results = {}

    for method_name, x_pred in methods.items():
        squared_error             = (x_pred - x_true) ** 2
        mean_squared_error        = np.mean(squared_error, axis=(1, 2, 3))
        rmse                      = np.sqrt(mean_squared_error)
        rmse_results[method_name] = rmse

    # legend order: best performance first (lowest time-averaged RMSE)
    order = sorted(methods, key=lambda m: np.mean(rmse_results[m]), reverse=True)

    fig, axes = plt.subplots(1, 1, figsize=plot_config["figsize"], sharey=False)

    time_steps = np.arange(len(next(iter(rmse_results.values()))))
    # markers at assimilation times only: every obs_interval
    # (same schedule as DiffusionFilter.run / ETKF)
    assim_steps = np.where(time_steps % obs_interval == 0)[0]

    for method_name in order:
        avg_rmse = np.mean(rmse_results[method_name])
        axes.plot(
            time_steps,
            rmse_results[method_name],
            label     = f"{method_name} (RMSE* = {avg_rmse:.3f})",
            color     = colors[method_name],
            linestyle = linestyles[method_name],
            linewidth = plot_config["linewidth"],
            alpha     = plot_config["line_alpha"]
        )
        axes.plot(
            time_steps[assim_steps],
            rmse_results[method_name][assim_steps],
            marker    = markers[method_name],
            linestyle = "None",
            markersize = 10,
            color     = colors[method_name],
            alpha     = plot_config["line_alpha"],
        )

    axes.set_xlabel('Time Step'   , fontsize  = plot_config["label_fontsize"])
    axes.set_ylabel('RMSE'        , fontsize  = plot_config["label_fontsize"])
    axes.legend(loc='best'        , fontsize  = plot_config["legend_fontsize"])
    axes.tick_params(axis = 'both', labelsize = plot_config["tick_fontsize"])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print("="*50)
    print(f"Kolmogorov Flow RMSE statistic ({model_size}x{model_size} Grid), best first:")
    for method_name in order:
        avg_rmse = np.mean(rmse_results[method_name])
        min_rmse = np.min(rmse_results[method_name])
        max_rmse = np.max(rmse_results[method_name])
        print(f"  {method_name}: avg_rmse={avg_rmse:.4f}, min_rmse={min_rmse:.4f}, max_rmse={max_rmse:.4f}")
    print("="*50)


# ============================================================================
# main program
# ============================================================================
# selectable assimilation schemes: name -> (inverse_method, x_t_init, save_tag)
# save_tag fixes the data-file base name (kflow_diff_{size}_{save_tag}_{x_t_init})
# so cross-combination variants share files with the classic naming convention
# that plot_kflow_rmse expects (e.g. kflow_diff_64_mmps_noise.npy).
DIFFUSION_SCHEMES = {
    'mmps':       ('p(x|y):mmps', 'sdedit', 'mmps'),
    'dps':        ('p(x|y):dps',  'noise',  'dps'),
}
# name -> inflation flag (False -> kflow_enkf_*_no_inflate.npy)
ETKF_SCHEMES = {
    'etkf':         False,
    'etkf_inflate': True,
}


def _switch_diffusion_scheme(filt, scheme):
    """Hot-switch the diffusion filter's posterior sampling method.

    Set attributes directly on the underlying DDPM (after construction)
    instead of re-instantiating, then rebuild the score guidance from opt.
    """
    method, x_t_init, _ = DIFFUSION_SCHEMES[scheme]
    filt.opt['sample']['inverse_method'] = method
    filt.opt['sample']['x_t_init']       = x_t_init
    filt.inverse_method = scheme            # run() reads this (clamp branch)

    raw = filt.model.diffusion
    if hasattr(raw, 'module'):
        raw = raw.module
    raw.sample_method    = method
    raw.score_guidance   = raw._build_guidance_method()

    # rebuild timesteps schedule (same logic as DDPM.set_noise_schedule)
    if raw.solver == 'ddim':
        full_schedule = raw._space_timesteps(raw.num_timesteps,
                                              raw.ddim_sample_steps)
    else:
        full_schedule = np.arange(0, raw.num_timesteps)

    raw.x_t_init = x_t_init
    if x_t_init == 'sdedit':
        raw.start_t = filt.opt['sample']['sdedit']['sdedit_start_t']
        raw.timesteps_schedule = full_schedule[full_schedule <= raw.start_t]
    else:
        raw.start_t = raw.num_timesteps
        raw.timesteps_schedule = full_schedule.copy()


def app(model_size, sample_size, total_steps, spinup_steps, reynolds=1000, obser_interval=1,
        schemes=('mmps', 'dps', 'etkf', 'etkf_inflate'), **kwargs):
    x_true, y_noise, x0_noise = None, None, None
    if p_is_master:
        x_true, y_noise = get_traj(model_size, reynolds, total_steps, spinup_steps, **kwargs)

        # truth-perturbed start: white noise around the first truth snapshot
        x0_noise = x_true[0] + rng_np.standard_normal(size=(sample_size,) + x_true[0].shape) * 2 * 0.1

    if dist.is_initialized():
        x0_noise = broadcast_numpy_float(x0_noise, src=0, device=device)
        x_true   = broadcast_numpy_float(x_true  , src=0, device=device)
        y_noise  = broadcast_numpy_float(y_noise , src=0, device=device)

        dist.barrier(device_ids=[local_rank])

    # one shared filter; diffusion schemes are hot-switched per scheme
    filt = DiffusionFilter(trainer=trainer, chain=chain, operator=operator,
                           model_size=model_size, sample_size=sample_size,
                           p_is_master=p_is_master, local_rank=local_rank,
                           device=device, opt=opt)

    for scheme in schemes:
        obs_suffix = "" if sigma_obs == 0.1 else f"_{sigma_obs}"
        if scheme in DIFFUSION_SCHEMES:
            method, x_t_init, save_tag = DIFFUSION_SCHEMES[scheme]
            _switch_diffusion_scheme(filt, scheme)
            if p_is_master:
                print(f"\n{'#' * 70}\n#  Diffusion scheme: {scheme} "
                      f"({method}, x_t_init={x_t_init})\n{'#' * 70}")
            filt.run(x0_noise, y_noise, sigma_obs, x_true=x_true,
                     obser_interval=obser_interval,
                     save_path=f"{data_dir}/kflow_diff_{model_size}_{save_tag}_{x_t_init}{obs_suffix}.npy")
        elif scheme in ETKF_SCHEMES:
            # ETKF is pure numpy, master only
            if p_is_master:
                inflate_suffix = "" if ETKF_SCHEMES[scheme] else "_no_inflate"
                ekf_save_path  = f"{data_dir}/kflow_enkf_{model_size}{inflate_suffix}.npy"
                print(f"\n{'#' * 70}\n#  ETKF scheme: {scheme} "
                      f"(inflation={ETKF_SCHEMES[scheme]})\n{'#' * 70}")
                ETKF(model_size, steps=total_steps, sample_size=sample_size,
                     y_noise=y_noise, x0_noise=x0_noise,
                     sigma_obs=kwargs.get('sigma_obs'),
                     obser_interval=obser_interval,
                     inflation=ETKF_SCHEMES[scheme],
                     save_path=ekf_save_path, x_true=x_true)
        else:
            raise ValueError(f"Unknown scheme: {scheme}")

if __name__ == "__main__":
    ################################# model setup #################################
    dt = 0.2; reynolds = 1000; nstep = 600; model_size = 64; sigma_obs = 0.1
    operator = operator_identity
    spinup_steps = 64       ; sigma_SDE  = 0.00
    sample_size  = 100      ; opt        = parse_args()
    torch_seed   = 42; numpy_seed = 42
    data_dir     = "./data/"; fig_dir    = "./fig/"; obser_interval = 30
    os.makedirs(fig_dir, exist_ok=True)
    # assimilation schemes to run, in order: 'mmps' / 'dps' / 'etkf' / 'etkf_inflate';
    # edit to run a subset
    schemes = ['mmps', 'dps', 'etkf', 'etkf_inflate']
    rng_np       = np.random.default_rng(numpy_seed)
    np.random.seed(numpy_seed); torch.manual_seed(torch_seed)
    ################################# model setup #################################

    chain       = make_chain(model_size, dt, reynolds)

    # initialize diffusion model and trainer
    model       = GaussianDiffusion(opt)
    trainer     = Trainer(model, opt)

    p_is_master = model.p_is_master
    local_rank  = model.local_rank
    device      = model.device

    app(model_size, sample_size, nstep, spinup_steps, reynolds=reynolds, sigma_SDE=sigma_SDE,
        sigma_obs=sigma_obs, operator=operator, obser_interval=obser_interval,
        schemes=schemes)
    if p_is_master:
        panel_rows, panel_cols = 1, 5
        assim_times            = np.arange(0, nstep, obser_interval)
        snapshot_steps         = assim_times[1::4]
        print(f"snapshot_steps = ", snapshot_steps)
        x_enkf_data            = np.load(f"{data_dir}/kflow_enkf_{model_size}.npy"              , allow_pickle=True).item()
        x_diff_mmps_sdedit_d   = np.load(f"{data_dir}/kflow_diff_{model_size}_mmps_sdedit.npy"  , allow_pickle=True).item()
        x_diff_dps_noise_d     = np.load(f"{data_dir}/kflow_diff_{model_size}_dps_noise.npy"    , allow_pickle=True).item()
        x_true                 = x_enkf_data['x_true'][snapshot_steps]
        y_obs                  = x_enkf_data['y_obs' ][snapshot_steps]
        x_enkf                 = np.mean(x_enkf_data['xa_samples'], axis=1)[snapshot_steps]
        x_diff_mmps_sdedit     = np.mean(x_diff_mmps_sdedit_d['xa_samples'], axis=1)[snapshot_steps]
        x_diff_dps_noise       = np.mean(x_diff_dps_noise_d['xa_samples']  , axis=1)[snapshot_steps]

        draw(vorticity(x_true            ).reshape(panel_rows, panel_cols, model_size, model_size), zoom=2, colorbar=True).save(f"{fig_dir}/kflow_true_size{model_size}.png")
        draw(vorticity(x_enkf            ).reshape(panel_rows, panel_cols, model_size, model_size), zoom=2, colorbar=True).save(f"{fig_dir}/kflow_enkf_size{model_size}.png")
        draw(vorticity(x_diff_mmps_sdedit).reshape(panel_rows, panel_cols, model_size, model_size), zoom=2, colorbar=True).save(f"{fig_dir}/kflow_mmps_sdedit_size{model_size}.png")
        draw(vorticity(x_diff_dps_noise  ).reshape(panel_rows, panel_cols, model_size, model_size), zoom=2, colorbar=True).save(f"{fig_dir}/kflow_dps_noise_size{model_size}.png")

        draw(vorticity(x_enkf            -x_true).reshape(panel_rows, panel_cols, model_size, model_size), zoom=2, cmap='RdBu_r', power=1.0,                      colorbar=True, with_rmse=True).save(f"{fig_dir}/kflow_diff_etkf_size{model_size}.png")
        draw(vorticity(x_diff_dps_noise  -x_true).reshape(panel_rows, panel_cols, model_size, model_size), zoom=2, cmap='RdBu_r', power=1.0, vmin=-0.2, vmax=0.2, colorbar=True, with_rmse=True).save(f"{fig_dir}/kflow_diff_dps_noise_size{model_size}.png")
        draw(vorticity(x_diff_mmps_sdedit-x_true).reshape(panel_rows, panel_cols, model_size, model_size), zoom=2, cmap='RdBu_r', power=1.0, vmin=-0.2, vmax=0.2, colorbar=True, with_rmse=True).save(f"{fig_dir}/kflow_diff_mmps_sdedit_size{model_size}.png")

        draw(vorticity(operator(x_diff_mmps_sdedit)-y_obs).reshape(panel_rows, panel_cols, model_size, model_size), zoom=2, cmap='RdBu_r', power=1.0, vmin=-0.2, vmax=0.2, colorbar=True, with_rmse=True).save(f"{fig_dir}/kflow_diff_mmps_sdedit_y_size{model_size}.png")
        draw(vorticity(operator(x_diff_dps_noise  )-y_obs).reshape(panel_rows, panel_cols, model_size, model_size), zoom=2, cmap='RdBu_r', power=1.0, vmin=-0.2, vmax=0.2, colorbar=True, with_rmse=True).save(f"{fig_dir}/kflow_diff_dps_noise_y_size{model_size}.png")
        draw(vorticity(operator(x_enkf            )-y_obs).reshape(panel_rows, panel_cols, model_size, model_size), zoom=2, cmap='RdBu_r', power=1.0,                      colorbar=True, with_rmse=True).save(f"{fig_dir}/kflow_diff_etkf_y_size{model_size}.png")

        draw(vorticity(x_diff_mmps_sdedit-x_diff_dps_noise ).reshape(panel_rows, panel_cols, model_size, model_size), zoom=2, cmap='RdBu_r', power=1.0, vmin=-0.2, vmax=0.2, colorbar=True, with_rmse=True).save(f"{fig_dir}/kflow_diff_ms_dn_size{model_size}.png")

    if dist.is_initialized():
        dist.destroy_process_group()
