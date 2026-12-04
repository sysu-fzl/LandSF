import torch
import socket
import torch.distributed as dist
import os
import re
from datetime import timedelta
import time
import sys


def set_random_seed(seed: int):
    """Set random seed for Python, NumPy, and PyTorch for reproducibility."""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BaseModel():
    def __init__(self, opt):
        self.opt = opt

        # Set random seed for reproducibility
        seed = opt.get('train', {}).get('seed', 42)
        set_random_seed(seed)

        self.is_ddp = False
        self.global_rank = 0
        self.world_size  = 1
        self.local_rank  = 0
        self.device = None

        if not torch.cuda.is_available():
            raise RuntimeError("No GPU available! Only support GPU training now.")

        # 1 single GPU case
        if self._is_single_gpu():
            print(f"[INFO] Single GPU detected, skip DDP initialization.")
            print(f"[DDP Env] Single GPU detected | global_rank: {self.global_rank}, local_rank: {self.local_rank}, world_size: {self.world_size}")
            self.device = torch.device("cuda:0")
            print(f"[DDP Single GPU] Init success | device : {self.device}")
            return

        # 2 multi-GPU case
        self._parse_dist_env()
        self._check_force_master_port()
        self._print_master_addr_info()
        self._init_ddp()

    def _parse_dist_env(self):
        """automated detect distributed environment."""
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            # Cause multi-GPU training is always launched by torchrun, so we first check torchrun env
            self.global_rank = int(os.environ["RANK"])
            self.world_size = int(os.environ["WORLD_SIZE"])
            self.local_rank = int(os.environ["LOCAL_RANK"])
            if self.p_is_master:
                print(f"[DDP Env] Torchrun detected | global_rank: {self.global_rank}, local_rank: {self.local_rank}, world_size: {self.world_size}")
                print(f"[DDP Env] CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not Set')}")

    def load_one_sample(self, data):
        pass

    def train_one_sample(self):
        pass

    def print_network(self):
        pass

    def set_device(self, x):
        """Assign different data types to device."""
        if isinstance(x, dict):
            for key, item in x.items():
                if item is not None:
                    x[key] = item.to(self.device)
        elif isinstance(x, list):
            for item in x:
                if item is not None:
                    item = item.to(self.device)
        else:
            x = x.to(self.device)
        return x

    def _init_ddp(self):
        # multi-GPU setting
        self.is_ddp = True

        torch.cuda.set_device(self.local_rank)
        self.device = torch.device(f"cuda:{self.local_rank}")

        try:
            dist.init_process_group(
                backend="nccl",
                init_method="env://",
                rank=self.global_rank,
                world_size=self.world_size,
                timeout=timedelta(seconds=1800)
            )
            torch.cuda.set_device(self.local_rank)
        except Exception as e:
            raise RuntimeError(f"DDP init failed: {e}")

        if self.p_is_master:
            print("="*30 + " initial DDP successfully " + "="*30)
            print(f"[DDP] Global Rank: {self.global_rank} | Local    Rank   : {self.local_rank}")
            print(f"[DDP] World Size : {self.world_size } | SLURM  Env : {'SLURM_JOB_NODELIST' in os.environ}")

        if dist.is_initialized():
            dist.barrier(device_ids=[self.local_rank])

    @property
    def p_is_master(self):
        return self.global_rank == 0

    def _is_single_gpu(self):
        """Check if running on a single GPU."""
        return int(os.environ.get("WORLD_SIZE", 1)) == 1

    def _is_single_node(self):
        """Check if running on a single node."""
        return int(os.environ.get("SLURM_JOB_NUM_NODES", 1)) == 1

    def _print_master_addr_info(self):
        import subprocess
        import socket

        # running on single machine
        if self._is_single_node():
            if self.p_is_master:
                print(f"[DDP Env] Single-node detected, use loopback address: 127.0.0.1, master_port: {os.environ['MASTER_PORT']}")
            return "127.0.0.1"
        else:
            # multi-node case, get master addr from SLURM
            try:
                slurm_nodelist = os.environ["SLURM_JOB_NODELIST"]
                cmd = f"scontrol show hostnames {slurm_nodelist} | head -n1"
                master_node = subprocess.check_output(cmd, shell=True, text=True).strip()
                master_addr_cmd = "ifconfig ib0 | grep -E 'inet (addr:)?' | awk '{print $2}' | sed 's/addr://' | head -n1"
                master_addr = subprocess.check_output(master_addr_cmd, shell=True, text=True).strip()
                if self.p_is_master:
                    print(f"[DDP SLURM] Multi-node detected, retrieved MASTER_ADDR from SLURM: {master_addr}")
            except Exception as e:
                error_msg = (
                    "[FATAL] SLURM_JOB_NODELIST exists but scontrol command failed. "
                    "Ensure you are running via yhrun/srun in Tianhe cluster."
                )
                print(error_msg, file=sys.stderr)
                sys.exit(1)

    def _check_force_master_port(self):
        """MASTER_PORT must be manually specified in multi-node SLURM env."""
        if self._is_single_node():
            # IN single-node env[SLURM/NO SLURM], read from environment
            # Since we use torchrun to run code, MASTER_PORT is auto assigned to 29500 if not specified
            master_port = os.environ.get("MASTER_PORT")
            if self.p_is_master:
                print(f"[INFO] Single-node detected. Using MASTER_PORT: {master_port}")
            return

        master_port = os.environ.get("MASTER_PORT")
        if not master_port or master_port == "29500":
            error_msg = (
            "[FATAL] Invalid MASTER_PORT. Specify a custom port via --master_port=<port_number> "
            "(e.g., 30001, 40000) when running torchrun."
            )
            if self.p_is_master:
                print(error_msg, file=sys.stderr)
            sys.exit(1)

        if self.p_is_master:
            print(f"[INFO] MASTER_PORT validation passed. Using manually specified port: {master_port}")
