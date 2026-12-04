import os
import sys
import time
import torch
import torch.nn as nn
import torch.multiprocessing as mp
import torch.distributed as dist
from tqdm import tqdm

from .data import TrainDataset
from torch.utils.data import DataLoader, DistributedSampler, Dataset
from .model import GaussianDiffusion
from datetime import timedelta



class Trainer:
    """Class for train and sampling of the model"""

    def __init__(self, model: GaussianDiffusion, opt, show_progress_bar: bool = None):
        self.model = model
        self.opt = opt
        self.local_rank = self.model.local_rank
        self.global_rank = self.model.global_rank
        self.world_size  = self.model.world_size
        self.is_ddp      = self.model.is_ddp
        self.device      = self.model.device
        self.p_is_master = self.model.p_is_master
        if show_progress_bar is None:
            # keep tqdm bars in an interactive terminal, but drop them when
            # stdout is redirected (e.g. tee'd to a log file) to avoid
            # thousands of progress-refresh lines in the log
            show_progress_bar = sys.stdout.isatty()
        self.show_progress_bar = show_progress_bar
        # Hook storage: each key is a hook name, value is a list of callables
        # Hooks are called at the end of each epoch: hook(epoch, avg_loss, lr)
        self._epoch_hooks = {}

        # Cumulative wall-clock per phase (train / finetune / sampling),
        # see report_timing()
        self._cum_time = {'train': 0.0, 'finetune': 0.0, 'sampling': 0.0}

    def report_timing(self):
        """Print cumulative wall-clock spent in train / finetune / sampling.

        tqdm bars are dropped when stdout is redirected to a log file, so
        this summary is the progress signal that survives there. Call it
        once at the end of a DA run (each train/finetune/sampling call
        already prints its own single-call time).
        """
        if not self.p_is_master:
            return
        total = sum(self._cum_time.values())
        print(f"\n{'=' * 60}")
        print(f"  Trainer timing: train={self._cum_time['train']:.1f}s, "
              f"finetune={self._cum_time['finetune']:.1f}s, "
              f"sampling={self._cum_time['sampling']:.1f}s, "
              f"total={total:.1f}s")
        print(f"{'=' * 60}")

    def register_epoch_hook(self, name: str, hook_fn: callable):
        """
        Register a hook that is called at the end of each epoch.

        Args:
            name: hook name (e.g. 'loss_curve')
            hook_fn: callable(epoch, avg_loss, lr), called after each epoch
        """
        if name not in self._epoch_hooks:
            self._epoch_hooks[name] = []
        self._epoch_hooks[name].append(hook_fn)

    def train(self, x, **kwargs):
        """
        Args:
            x: training data, can be a Dataset or a dict with 'x0' and optional 'cond'
            **kwargs: optional arguments
                persistent_workers (bool): whether to use persistent workers in DataLoader
                collate_fn (callable): custom collate function for DataLoader
                model_save_name (str): base name for saving model checkpoints
                multiprocessing_context (str): multiprocessing context for DataLoader
        """
        # parse arguments from kwargs
        num_workers            = self.opt['train'].get('num_data_workers', 6)
        # persistent_workers requires num_workers > 0 (torch raises ValueError otherwise)
        persistent_workers     = kwargs.get('persistent_workers', False) and num_workers > 0
        collate_fn             = kwargs.get('collate_fn'            , None          )
        model_save_name        = kwargs.get('model_save_name'       , "checkpoint_E")
        multiprocessing_context = kwargs.get('multiprocessing_context', None         )

        t0 = time.time()

        if isinstance(x, Dataset):
            train_dataset = x
        else:
            train_dataset = TrainDataset(x['x0'], x.get('cond', None))
        train_sampler = None
        if self.is_ddp:
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=self.world_size,
                rank = self.global_rank,
                shuffle=True,  # shuffle should control by sampler by DDP
                drop_last=True
            )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.opt['train']['batch_size'],
            shuffle=False if self.is_ddp else True,  # DDP下禁用shuffle
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=persistent_workers,
            prefetch_factor=5 if persistent_workers else None,
            collate_fn=collate_fn,
            multiprocessing_context=multiprocessing_context,
        )

        self.model.set_diffusion_schedule(self.opt['train']['noise_schedule'])
        self.model.diffusion.train()
        num_epochs = self.opt['train']['epochs']

        epoch_pbar = tqdm(
            range(num_epochs),
            desc='Training',
            total=num_epochs,
            leave=True,
            dynamic_ncols=True,
            postfix={'avg_loss': '0.0000'},
            disable=not (self.p_is_master and self.show_progress_bar)
        )

        for epoch in epoch_pbar:
            if self.is_ddp:
                train_sampler.set_epoch(epoch)

            epoch_loss = 0
            num_batches = len(train_loader)
            batch_pbar = tqdm(
                train_loader,
                desc=f'Epoch {epoch}/{num_epochs}',
                disable=not (self.p_is_master and self.show_progress_bar),
                leave=False
            )

            for _, train_data in enumerate(batch_pbar):
                train_data = self.model.set_device(train_data)

                self.model.load_one_sample(train_data)
                self.model.train_one_sample()
                # self.model.scheduler.step()

                loss = self.model.log_dict['loss']
                epoch_loss += loss.item() if isinstance(loss, torch.Tensor) else loss
                batch_pbar.set_postfix({'loss': f'{loss:.5f}'})

            avg_train_loss = epoch_loss / num_batches
            if self.is_ddp:
                avg_loss_tensor = torch.tensor([avg_train_loss], device=self.model.device)
                dist.all_reduce(avg_loss_tensor, op=dist.ReduceOp.SUM)
                avg_train_loss = (avg_loss_tensor / self.world_size).item()

            if self.p_is_master:
                current_lr = self.model.optimizer.param_groups[0]['lr']
                epoch_pbar.set_postfix({
                    'epoch': epoch+1,
                    'avg_loss': f'{avg_train_loss:.5f}',
                    'last_loss': f'{loss:.5f}',
                    'lr': f'{current_lr:.2e}'
                })
                # Call epoch hooks (non-master ranks skip plotting)
                for hook_list in self._epoch_hooks.values():
                    for hook_fn in hook_list:
                        hook_fn(epoch + 1, avg_train_loss, current_lr)

                # print(f"Epoch {epoch} Summary:")
                # print(f"  Train Loss: {avg_train_loss:.4f}")

            if hasattr(self.model, 'scheduler'):
                self.model.scheduler.step()

            if (epoch + 1) % self.opt['train']['save_epoch_freq'] == 0 or (epoch + 1) == num_epochs:
                self.model.save_network(epoch, save_name=model_save_name)

        epoch_pbar.close()
        # Explicitly shut down persistent workers to prevent fd leak (pipe accumulation)
        if hasattr(train_loader, '_iterator') and train_loader._iterator is not None:
            train_loader._iterator._shutdown_workers()
        del train_loader
        if self.is_ddp:
            del train_sampler

        # wall-clock timing (survives into log files where tqdm bars are dropped)
        if self.p_is_master:
            dt = time.time() - t0
            self._cum_time['train'] += dt
            print(f"[Train] {num_epochs} epochs took {dt:.1f}s")

    def finetune(self, finetune_data, finetune_epochs=100, **kwargs):
        """
        Args:
            finetune_data: finetuning data, should be a dict with 'x0' and optional 'cond' or a Dataset
            finetune_epochs (int): number of epochs for finetuning
            **kwargs: optional arguments
                persistent_workers (bool): whether to use persistent workers in DataLoader
                collate_fn (callable): custom collate function for DataLoader
                model_save_name (str): base name for saving model checkpoints
                multiprocessing_context (str): multiprocessing context for DataLoader
        """
        # parse arguments from kwargs
        num_workers = self.opt['train'].get('num_data_workers', 6)
        # persistent_workers requires num_workers > 0 (torch raises ValueError otherwise)
        persistent_workers = kwargs.get('persistent_workers', False) and num_workers > 0
        collate_fn = kwargs.get('collate_fn', None)
        model_save_name = kwargs.get('model_save_name', "finetune_E")
        multiprocessing_context = kwargs.get('multiprocessing_context', None)

        t0 = time.time()

        if isinstance(finetune_data, Dataset):
            finetune_dataset = finetune_data
        else:
            finetune_dataset = TrainDataset(finetune_data['x0'], finetune_data.get('cond', None))

        finetune_sampler = None
        if self.is_ddp:
            finetune_sampler = DistributedSampler(
                finetune_dataset,
                num_replicas=self.world_size,
                rank = self.global_rank,
                shuffle=True,  # shuffle should control by sampler by DDP
                drop_last=True
            )

        finetune_loader = DataLoader(
            finetune_dataset,
            batch_size=min(self.opt['train']['batch_size'], len(finetune_dataset)),
            shuffle=False if self.is_ddp else True,  # DDP下禁用shuffle
            sampler=finetune_sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=persistent_workers,
            prefetch_factor=5 if persistent_workers else None,
            collate_fn=collate_fn,
            multiprocessing_context=multiprocessing_context,
        )

        self.model.set_diffusion_schedule(self.opt['train']['noise_schedule'])
        self.model.diffusion.train()
        num_epochs = finetune_epochs

        epoch_pbar = tqdm(
            range(num_epochs),
            desc='Finetuning',
            total=num_epochs,
            leave=True,
            dynamic_ncols=True,
            postfix={'avg_loss': '0.0000'},
            disable=not (self.p_is_master and self.show_progress_bar)
        )

        for epoch in epoch_pbar:
            if self.is_ddp:
                finetune_sampler.set_epoch(epoch)

            epoch_loss = 0
            num_batches = len(finetune_loader)
            batch_pbar = tqdm(
                finetune_loader,
                desc=f'Epoch {epoch}/{num_epochs}',
                disable=not (self.p_is_master and self.show_progress_bar),
                leave=False   #  whether show the batch_pbar
            )

            for _, finetune_batch in enumerate(batch_pbar):
                finetune_batch = self.model.set_device(finetune_batch)

                self.model.load_one_sample(finetune_batch)
                self.model.train_one_sample()
                # self.model.scheduler.step()

                loss = self.model.log_dict['loss']
                epoch_loss += loss.item() if isinstance(loss, torch.Tensor) else loss
                batch_pbar.set_postfix({'loss': f'{loss:.5f}'})

            avg_finetune_loss = epoch_loss / num_batches
            if self.is_ddp:
                avg_loss_tensor = torch.tensor([avg_finetune_loss], device=self.model.device)
                dist.all_reduce(avg_loss_tensor, op=dist.ReduceOp.SUM)
                avg_finetune_loss = (avg_loss_tensor / self.world_size).item()

            if self.p_is_master:
                current_lr = self.model.optimizer.param_groups[0]['lr']
                epoch_pbar.set_postfix({
                    'epoch': epoch+1,
                    'avg_loss': f'{avg_finetune_loss:.5f}',
                    'last_loss': f'{loss:.5f}',
                    'lr': f'{current_lr:.2e}'
                })
                # Call epoch hooks
                for hook_list in self._epoch_hooks.values():
                    for hook_fn in hook_list:
                        hook_fn(epoch + 1, avg_finetune_loss, current_lr)

                # print(f" Epoch {epoch} Summary:")
                # print(f"   Loss: {avg_finetune_loss:.4f}")

            if self.p_is_master and hasattr(self.model, 'scheduler'):
                self.model.scheduler.step()

            if (epoch + 1) % self.opt['train']['save_epoch_freq'] == 0 or (epoch + 1) == num_epochs:
                self.model.save_network(epoch, save_name=model_save_name)

        epoch_pbar.close()
        # Explicitly shut down persistent workers to prevent fd leak (pipe accumulation)
        if hasattr(finetune_loader, '_iterator') and finetune_loader._iterator is not None:
            finetune_loader._iterator._shutdown_workers()
        del finetune_loader
        if self.is_ddp:
            del finetune_sampler

        # wall-clock timing (survives into log files where tqdm bars are dropped)
        if self.p_is_master:
            dt = time.time() - t0
            self._cum_time['finetune'] += dt
            print(f"[Finetune] {num_epochs} epochs took {dt:.1f}s")

    def sampling(self, x_total, n_total, **kwargs):
        """Generate samples from the diffusion model.

        Args:
            x_total: Input data dictionary with keys 'y' (observations) and/or 'cond' (conditioning).
            n_total: Total number of samples to generate.
            **kwargs: Additional arguments passed to diffusion_model.sample:
                - operator: Observation operator for data assimilation (e.g., operator_obs). Required for DPS.
                - sigma_obs: Observation noise standard deviation. Required for DPS.
                - x0_std: Standard deviation for denormalization (optional).
                - mask_score: Model grid mask for score computation, marks cells with observations (optional).
                - Other model-specific parameters.

        Returns:
            Generated samples as numpy array.
        """
        # Extract operator and sigma_obs from kwargs for validation
        operator  = kwargs.get('operator', None)
        sigma_obs = kwargs.get('sigma_obs', None)

        # DPS/MMPS methods require operator and sigma_obs
        sample_method = getattr(self.model.diffusion, 'sample_method', None)
        if sample_method in ("p(x|y):dps", "p(x|y):mmps"):
            if operator is None or sigma_obs is None:
                raise ValueError(f"Sampling method '{sample_method}' requires 'operator' and 'sigma_obs' in kwargs")

        self.model.diffusion.eval()

        t0 = time.time()
        if self.is_ddp:
            result = self._sampling_ddp(x_total, n_total, **kwargs)
        else:
            result = self._sampling(x_total, n_total, **kwargs)
        if self.p_is_master:
            dt = time.time() - t0
            self._cum_time['sampling'] += dt
            print(f"[Sampling] {n_total} samples took {dt:.1f}s")
        return result

    def _sampling_ddp(self, x_total, n_total, **kwargs):
        rank       = self.global_rank
        world_size = self.world_size

        dist.barrier(device_ids=[self.local_rank])

        base       = n_total // world_size
        n_per_rank = [base] * world_size
        for i in range(n_total % world_size):
            n_per_rank[i] += 1

        n_local   = n_per_rank[rank]
        start_idx = sum(n_per_rank[:rank])
        end_idx   = start_idx + n_local

        if self.p_is_master:
            print(f"[DDP Mode] Total samples: {n_total}, split to ranks: {n_per_rank}")

        y       = x_total.get('y'   , None)
        cond    = x_total.get('cond', None)
        x0      = x_total.get('x0'  , None)
        x_local = {
            'y'   : y[start_idx:end_idx].to(self.device)    if y    is not None else None,
            'cond': cond[start_idx:end_idx].to(self.device) if cond is not None else None,
            'x0'  : x0[start_idx:end_idx].to(self.device)   if x0   is not None else None
        }

        if self.is_ddp and hasattr(self.model.diffusion, "module"):
            diffusion_model = self.model.diffusion.module
        else:
            diffusion_model = self.model.diffusion

        with torch.no_grad():
            samples_local = diffusion_model.sample(
                x_local,
                n_local,
                device=self.device,
                show_progress_bar=self.show_progress_bar,
                **kwargs
            )

        if self.p_is_master:
            all_samples = torch.zeros((n_total,) + samples_local.shape[1:], device=self.device)
            all_samples[start_idx:end_idx] = samples_local
            for r in range(1, world_size):
                r_start = sum(n_per_rank[:r])
                r_end   = r_start + n_per_rank[r]
                temp    = torch.zeros((n_per_rank[r],) + samples_local.shape[1:], device=self.device)
                dist.recv(temp, src=r)
                all_samples[r_start:r_end] = temp
            all_samples = all_samples.cpu().numpy()
            print(f"[Rank 0] DDP sampling complete, total samples: {all_samples.shape}")
            return all_samples
        else:
            dist.send(samples_local, dst=0)
            return None

    def _sampling(self, x_total, n_total, **kwargs):
        print(f"[Single-GPU Mode] Sampling {n_total} samples on device {self.device}")

        x_full = {
            'y'   : x_total.get('y'   , None).to(self.device) if x_total.get('y')    is not None else None,
            'cond': x_total.get('cond', None).to(self.device) if x_total.get('cond') is not None else None,
            'x0'  : x_total.get('x0'  , None).to(self.device) if x_total.get('x0')   is not None else None
        }

        diffusion_model = self.model.diffusion

        with torch.no_grad():
            samples_full = diffusion_model.sample(
                x_full,
                n_total,
                device=self.device,
                show_progress_bar=self.show_progress_bar,
                **kwargs
            )

        samples_np = samples_full.cpu().numpy()
        print(f"[Single-GPU Mode] Sampling complete, total samples: {samples_np.shape}")
        return samples_np
