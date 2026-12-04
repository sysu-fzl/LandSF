import os
import functools
from collections import OrderedDict

from numpy import broadcast

import torch
import torch.nn as nn
import torch.optim as optim
from torchinfo import summary
import torch.distributed as dist

from .base import BaseModel
from .denoiser import UNet, LinearNet
from .DDPM import DDPM


class GaussianDiffusion(BaseModel):
    """
    A high-level wrapper for training and evaluating Denoising Diffusion
    Probabilistic Models (DDPM). This class integrates the denoising network,
    diffusion process, optimization utilities, noise scheduling, checkpoint
    management, and training/testing basic routines into a unified interface.

    This module constructs a complete DDPM system consisting of:
      • A U-Net denoiser predicting ε or x₀ depending on the chosen objective.
      • A GaussianDiffusion module implementing forward diffusion
        q(x_t | x_{t-1}) / q(x_t | x_0) and learned backward process
        p_θ(x_{t-1} | x_t), including sampling logic.
      • Training utilities (optimizers, schedulers, gradient clipping).
      • Noise schedule configuration for both training and inference phases.
      • Checkpoint saving/loading and network summarization.

    The class supports both single-GPU and multi-GPU DataParallel execution.
    If multiple GPU IDs are provided, the diffusion module is wrapped in
    torch.nn.DataParallel. All components are moved to the active device using
    set_device().
    """
    def __init__(self, opt):
        super().__init__(opt)

##############################################################################
# Define model architecture by options
##############################################################################
        # define denoiser network
        embed_method = opt['model'].get('embed_method', 'Gaussian')
        if opt['model']['2d']:
            self.denoiser = UNet(
                img_size=opt['model']['height_2d'],
                in_channel=opt['model']['in_channel_2d'],
                out_channel=opt['model']['out_channel_2d'],
                embed_dim=opt['model']['embed_dim'],
                norm_groups=opt['model']['groups'],
                dropout=opt['model']['dropout'],
                channel_mults=tuple(opt['model']['channel_mults']),
                num_blocks=opt['model']['num_blocks'],
                embed_method=embed_method
            )
        elif opt['model']['1d']:
            self.denoiser = LinearNet(
                in_channel=opt['model']['in_channel_1d'],
                embed_dim=opt['model']['embed_dim'],
                embed_method=embed_method
            )

        self.diffusion = DDPM(
            denoiser=self.denoiser,
            opt=opt
        )
        self.diffusion.global_rank = self.global_rank
        self.diffusion.world_size  = self.world_size
        self.diffusion.p_is_master = self.p_is_master
        self.diffusion.local_rank  = self.local_rank
        self.diffusion.is_ddp      = self.is_ddp
        # print initialization info only on master process
        if self.p_is_master:
            print(f"Initialized GaussianDiffusion with solver={self.diffusion.solver}, sample_method={self.diffusion.sample_method}, x_t_init={self.diffusion.x_t_init}, start_t={self.diffusion.start_t}")

##############################################################################
# Initialized model weights during training phase
##############################################################################
        # initialize weighted of diffusion model
        if opt['phase'] == 'train':
            self.init_weights(self.diffusion, init_type=opt['train']['init_method'])

##############################################################################
# Move model to device and handle multi-GPU if needed
##############################################################################
        assert torch.cuda.is_available()

        self.diffusion = self.diffusion.to(self.device)

        if dist.is_initialized():
            dist.barrier(device_ids=[self.local_rank])

        if self.is_ddp:
            self.diffusion = nn.parallel.DistributedDataParallel(self.diffusion, device_ids=[self.local_rank], output_device=self.local_rank)

##############################################################################
# Setup noise schedule for both training or validation phase (?)
##############################################################################
        if opt['phase'] == 'train' or opt['phase'] == "finetune":
            self.set_diffusion_schedule(opt['train']['noise_schedule'])
        elif opt['phase'] == 'sample':
            self.set_diffusion_schedule(opt['sample']['noise_schedule'])

##############################################################################
# Define optimizers and learning schedulers for training phase
##############################################################################
        if opt['phase'] == 'train' or opt['phase'] == "finetune":
            self.set_optimizer()
            self.set_learning_schedule()

##############################################################################
# Setup paths for checkpoints and results
##############################################################################
        self.path_ckp = opt['path']['path_ckp']

##############################################################################
# Define logging dictionary
##############################################################################
        if opt['phase'] == 'train' or opt['phase'] == 'finetune':
            self.log_dict = OrderedDict()

##############################################################################
# print model information for diagnosis
##############################################################################
        if self.p_is_master:
            self.print_network()

        if self.is_ddp and dist.is_initialized():
            dist.barrier(device_ids=[self.local_rank])

##############################################################################
# Initialized model weights functions
##############################################################################
    def _weights_init_normal(self, model: nn.Module, std: float = 0.02) -> None:
        """Initializes model weights from Gaussian distribution."""
        classname = model.__class__.__name__
        if classname in ['LinearNet', 'UNet', 'GaussianDiffusion', 'Sequential',
                        'ModuleList', 'ModuleDict', 'DataParallel']:
            return
        if classname.find("Conv") != -1:
            nn.init.normal_(model.weight.data, 0.0, std)
            if model.bias is not None:
                model.bias.data.zero_()
        elif classname.find("Linear") != -1:
            nn.init.normal_(model.weight.data, 0.0, std)
            if model.bias is not None:
                model.bias.data.zero_()
        elif classname.find("BatchNorm2d") != -1:
            nn.init.normal_(model.weight.data, 1.0, std)
            nn.init.constant_(model.bias.data, 0.0)

    def _weights_init_kaiming(self, model: nn.Module, scale: float = 1) -> None:
        """He initialization of model weights."""
        classname = model.__class__.__name__
        if classname in ['LinearNet', 'UNet', 'GaussianDiffusion', 'Sequential',
                        'ModuleList', 'ModuleDict', 'DataParallel']:
            return
        if classname.find("Conv2d") != -1:
            nn.init.kaiming_normal_(model.weight.data)
            model.weight.data *= scale
            if model.bias is not None:
                model.bias.data.zero_()
        elif classname.find("Linear") != -1:
            nn.init.kaiming_normal_(model.weight.data)
            model.weight.data *= scale
            if model.bias is not None:
                model.bias.data.zero_()
        elif classname.find("BatchNorm2d") != -1:
            nn.init.constant_(model.weight.data, 1.0)
            nn.init.constant_(model.bias.data, 0.0)

    def _weights_init_orthogonal(self, model: nn.Module) -> None:
        """Fills the model weights to be orthogonal matrices."""
        classname = model.__class__.__name__
        if classname in ['LinearNet', 'UNet', 'GaussianDiffusion', 'Sequential',
                        'ModuleList', 'ModuleDict', 'DataParallel']:
            return
        if classname.find("Conv") != -1:
            nn.init.orthogonal_(model.weight.data)
            if model.bias is not None:
                model.bias.data.zero_()
        elif classname.find("Linear") != -1:
            nn.init.orthogonal_(model.weight.data)
            if model.bias is not None:
                model.bias.data.zero_()
        elif classname.find("BatchNorm2d") != -1:
            nn.init.constant_(model.weight.data, 1.0)
            nn.init.constant_(model.bias.data, 0.0)

    def init_weights(self, net: nn.Module, init_type: str = "kaiming", scale: float = 1, std: float = 0.02) -> None:
        """Initializes network weights."""
        if init_type == "normal":
            weights_init_normal_ = functools.partial(self._weights_init_normal, std=std)
            net.apply(weights_init_normal_)
        elif init_type == "kaiming":
            weights_init_kaiming_ = functools.partial(self._weights_init_kaiming, scale=scale)
            net.apply(weights_init_kaiming_)
        elif init_type == "orthogonal":
            net.apply(self._weights_init_orthogonal)
        else:
            raise NotImplementedError("Initialization method [{:s}] not implemented".format(init_type))

##############################################################################
# Setup noise and learning schedule functions
##############################################################################
    def set_diffusion_schedule(self, schedule_opt):
        """Setup noise schedule for diffusion process"""
        if hasattr(self.diffusion, 'module'):
            self.diffusion.module.set_noise_schedule(
                schedule_opt=schedule_opt,
                device=self.device
            )
        else:
            self.diffusion.set_noise_schedule(
                schedule_opt=schedule_opt,
                device=self.device
            )

    def set_optimizer(self):
        """Setup optimizer for training"""
        train_opt = self.opt['train']
        optim_params = []

        if hasattr(self.diffusion, 'module'):
            network = self.diffusion.module
        else:
            network = self.diffusion

        for k, v in network.named_parameters():
            if v.requires_grad:
                optim_params.append(v)

        if train_opt['optimizer'] == 'Adam':
            self.optimizer = optim.Adam(
                optim_params,
                lr=train_opt['lr'],
                betas=(train_opt.get('beta1', 0.9), train_opt.get('beta2', 0.999)),
                weight_decay=train_opt.get('weight_decay', 0)
            )
        elif train_opt['optimizer'] == 'AdamW':
            self.optimizer = optim.AdamW(
                optim_params,
                lr=train_opt['lr'],
                betas=(train_opt.get('beta1', 0.9), train_opt.get('beta2', 0.999)),
                weight_decay=train_opt.get('weight_decay', 0.01)
            )
        else:
            raise NotImplementedError(f'Optimizer {train_opt["optimizer"]} not implemented')

    def reset_optimizer(self, lr: float = None, schedule_epochs: int = None):
        """
        Reset optimizer state by rebuilding it, optionally with a new learning rate and scheduler period.

        Args:
            lr: optional new learning rate. If None, keeps the current lr.
            schedule_epochs: optional scheduler period (used as T_max for CosineAnnealingLR,
                           T_0 for CosineAnnealingWarmRestarts). If None, uses 'epochs' from config.
        """
        current_lr = lr if lr is not None else self.optimizer.param_groups[0]['lr']
        self.set_optimizer()  # rebuild optimizer (state cleared, params re-bound)
        for pg in self.optimizer.param_groups:
            pg['lr'] = current_lr

        # Rebuild scheduler with new period if specified
        if schedule_epochs is not None:
            self.set_learning_schedule(schedule_epochs=schedule_epochs)

    def set_learning_schedule(self, schedule_epochs: int = None):
        """Setup learning rate scheduler.

        Args:
            schedule_epochs: optional scheduler period. If None, uses 'epochs' from config.
                            - CosineAnnealingLR: uses as T_max
                            - CosineAnnealingWarmRestarts: uses as T_0
                            - MultiStepLR: not used (uses milestones from config)
        """
        if schedule_epochs is None:
            schedule_epochs = self.opt['train'].get('epochs', 1000)

        if self.opt['train']['lr_schedule'] == 'MultiStepLR':
            milestones = self.opt['train'].get('milestones', [20000])
            gamma = self.opt['train'].get('lr_gamma', 0.5)
            self.scheduler = optim.lr_scheduler.MultiStepLR(
                self.optimizer,
                milestones=milestones,
                gamma=gamma
            )
        elif self.opt['train']['lr_schedule'] == 'CosineAnnealingLR':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=schedule_epochs,
                eta_min=self.opt['train'].get('eta_min', 1e-6)
            )
        elif self.opt['train']['lr_schedule'] == 'CosineAnnealingWarmRestarts':
            self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=schedule_epochs,
                T_mult=self.opt['train'].get('T_mult', 1),
                eta_min=self.opt['train'].get('eta_min', 1e-6)
            )
        else:
            self.scheduler = None

##############################################################################
# Basic functions for training and testing
##############################################################################
    def load_one_sample(self, data):
        """Load one sample training data into device"""
        self.data = self.set_device(data)

    def train_one_sample(self):
        """Train the model using one sample"""
        self.optimizer.zero_grad()

        # forward pass
        loss = self.diffusion(self.data)
        if loss.dim() > 0:
            loss = loss.mean()

        # backward pass
        loss.backward()

        # gradient clipping
        if self.opt['train']['grad_clip'] > 0:
            torch.nn.utils.clip_grad_norm_(
                self.diffusion.parameters(),
                self.opt['train']['grad_clip']
            )

        # optimizer step
        self.optimizer.step()

        # log loss
        self.log_dict['loss'] = loss.item()

    def print_network(self) -> None:
        """Prints the network architecture using torchinfo."""
        # Get the actual model (handle DataParallel)
        network = self.diffusion.module if hasattr(self.diffusion, 'module') else self.diffusion

        # Create dummy input based on model type
        if self.opt['model']['2d']:
            x = {
                'x0': torch.randn(1, self.opt['model']['in_channel_2d'],
                                self.opt['model']['height_2d'],
                                self.opt['model']['width_2d']).to(self.device),
            }
            if self.opt['model']['conditional']:
                x['cond'] = torch.randn(1, self.opt['model']['in_channel_2d'],
                                    self.opt['model']['height_2d'],
                                    self.opt['model']['width_2d']).to(self.device)
        elif self.opt['model']['1d']:
            x = {
                'x0': torch.randn(1, self.opt['model']['in_channel_1d']).to(self.device),
            }
            if self.opt['model']['conditional']:
                x['cond'] = torch.randn(1, self.opt['model']['in_channel_1d']).to(self.device)

        # Print detailed summary
        print("="*50)
        if hasattr(self.diffusion, 'module'):
            print(f"Model: DistributedDataParallel({network.__class__.__name__})")
            print(f"GPUs: {self.world_size}")
        else:
            print(f"Model: {network.__class__.__name__}")
        print("="*50)

        # Print detailed summary
        summary(
            network,
            input_data=(x,),
            depth=4,
            col_names=["input_size", "output_size", "num_params", "trainable"],
            row_settings=["var_names"],
            verbose=1
        )

    def save_network(self, epoch: int, save_name: str = "checkpoint_E") -> None:
        """Saves the network checkpoint."""
        if not self.p_is_master:
            return

        diffusion_state = self.diffusion.module.state_dict() if hasattr(self.diffusion, 'module') else self.diffusion.state_dict()
        diffusion_state = {k.replace("module.", ""): v for k, v in diffusion_state.items()}

        for key, param in diffusion_state.items():
            diffusion_state[key] = param.cpu()

        checkpoint = {
            "epoch": epoch,
            "model": diffusion_state,
            "lr_schedule": self.scheduler.state_dict() if hasattr(self, 'scheduler') else None,
            "optimizer": self.optimizer.state_dict() if hasattr(self, 'optimizer') else None,
        }

        path_save = os.path.join(self.path_ckp, f"{save_name}{epoch}.pth")
        os.makedirs(self.path_ckp, exist_ok=True)
        torch.save(checkpoint, path_save)
        print(f"Saved model checkpoint to {path_save}")

    def load_network(self, load_name: str = "checkpoint_E") -> None:
        """Load network parameters from checkpoint."""
        if self.opt['phase'] == 'sample' or self.opt['phase'] == 'finetune':
            network = self.diffusion.module if hasattr(self.diffusion, "module") else self.diffusion

            if os.path.isdir(self.path_ckp):
                try:
                    checkpoint_files = [f for f in os.listdir(self.path_ckp) if f.startswith(load_name) and f.endswith('.pth')]
                    if not checkpoint_files:
                        raise FileNotFoundError(f"No checkpoint files starting with {load_name} found in {self.path_ckp}")

                    checkpoint_files.sort(key=lambda x: int(''.join(filter(str.isdigit, x.replace(load_name, '').split('.')[0]))))
                    checkpoint_path = os.path.join(self.path_ckp, checkpoint_files[-1])
                    if not os.path.isfile(checkpoint_path):
                        raise FileNotFoundError(f"Checkpoint file {checkpoint_path} not found")

                    if self.p_is_master:
                        print(f"Loading checkpoint: {checkpoint_path}")

                    checkpoint = torch.load(checkpoint_path, map_location=self.device)
                    network.load_state_dict(checkpoint['model'], strict=True)

                    if hasattr(self, 'optimizer') and 'optimizer' in checkpoint:
                        self.optimizer.load_state_dict(checkpoint['optimizer'])
                    if hasattr(self, 'scheduler') and 'lr_schedule' in checkpoint:
                        self.scheduler.load_state_dict(checkpoint['lr_schedule'])

                    if self.p_is_master:
                        print("Checkpoint loaded successfully")
                except Exception as e:
                    raise RunTimeError(f"Failed to load checkpoint from directory {self.path_ckp}: {e}")
            else:
                raise NotADirectoryError(f"Checkpoint path {self.path_ckp} is not a valid directory")
