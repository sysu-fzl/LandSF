import math
from functools import partial

from seaborn.utils import adjust_legend_subtitles
import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist

from .guidance_method import ScoreGuidance


class DDPM(nn.Module):
    """
    Gaussian diffusion process supporting both unconditional and conditional
    denoising models, with customizable noise schedules and sampling solvers.

    Args:
        denoiser (nn.Module):
            The neural network used to predict either noise ε, the clean image x0,
            depending on the training objective. Typically a UNet.

        timesteps (int):
            Total number of diffusion steps T. Controls the granularity of the
            forward q(x_t | x_{t-1}) and reverse p(x_{t-1} | x_t) process.
            A common choice is 1000 steps.

        objective (str):
            The training target of the diffusion model:
                - "pred_eps":     model predicts the added noise ε_t
                - "pred_x0":        model predicts the clean signal x0
            Determines how x0 and noise are reconstructed during training and sampling.

        conditional (bool):
            Whether the diffusion model is conditioned on external information.
            If True, the denoiser receives concatenated inputs (e.g., concatenation
            of x_t with a low-resolution or masked input). If False, the model
            performs unconditional generation.

        schedule_opt (dict):
            Configuration dictionary describing the forward noise schedule,
            such as:
                {
                    "schedule": "cosine" | "linear" | "warmup",
                    "beta_start": ...,
                    "beta_end": ...,
                    "warmup_frac": ...
                }
            These hyperparameters define β_t, α_t = 1-β_t, and ᾱ_t,
            which govern the forward diffusion q(x_t | x_0).

        solver (str):
            The sampling algorithm used for reverse diffusion, such as:
                - "ddpm":        ancestral DDPM sampling
                - "ddim":        deterministic DDIM sampling
                - "euler":       Euler-Maruyama score-based sampling
            This determines how p(x_{t-1}|x_t) is approximated at inference time.
    """
    def __init__(self,
                 denoiser: nn.Module,
                 opt: dict):
        super().__init__()
        self.denoiser = denoiser
        self.opt = opt
        self.num_timesteps = opt['model']['timesteps']
        self.objective = opt['model']['objective']
        self.conditional = opt['model']['conditional']

        # for fast sampling
        self.solver = opt['sample']['solver']
        if self.solver == 'ddim':
            self.ddim_sample_steps = opt['sample']['ddim']['ddim_sample_steps']
            self.ddim_eta          = opt['sample']['ddim']['ddim_eta']

        # for guidance sampling
        self.sample_method = opt['sample']['inverse_method']
        if self.sample_method == 'p(x)':
            self.x_t_init = 'noise'
        elif self.sample_method == 'p(x|y):sdedit':
            self.x_t_init = 'sdedit'
        else:
            self.x_t_init = opt['sample'].get('x_t_init', 'noise')  # 'noise', 'sdedit'

        if self.x_t_init == 'sdedit':
            self.start_t = opt['sample']['sdedit']['sdedit_start_t']
        else:
            self.start_t = self.num_timesteps

        self.clip_x0_bound = None

    def _build_guidance_method(self) -> ScoreGuidance:
        """Build the score guidance strategy based on sample_method."""
        from .guidance_method import get_score_guidance
        return get_score_guidance(self.sample_method, self.opt, self.p_is_master)

##############################################################################
# Set up noise schedule
##############################################################################
    def _warmup_beta(self,
                     linear_start,
                     linear_end,
                     n_timestep,
                     warmup_frac):
        """Create a warmup beta schedule"""
        betas = linear_end * np.ones(n_timestep, dtype=np.float64)
        warmup_time = int(n_timestep * warmup_frac)
        betas[:warmup_time] = np.linspace(linear_start, linear_end, warmup_time, dtype=np.float64)
        return betas

    def _make_beta_schedule(self,
                            schedule,
                            n_timestep,
                            linear_start=1e-4,
                            linear_end=2e-2,
                            cosine_s=8e-3):
        if schedule == 'quad':
            betas = np.linspace(linear_start ** 0.5, linear_end ** 0.5, n_timestep, dtype=np.float64) ** 2
        elif schedule == 'linear':
            betas = np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64)
        elif schedule == 'warmup10':
            betas = self._warmup_beta(linear_start, linear_end, n_timestep, 0.1)
        elif schedule == 'warmup50':
            betas = self._warmup_beta(linear_start, linear_end, n_timestep, 0.5)
        elif schedule == 'const':
            betas = linear_end * np.ones(n_timestep, dtype=np.float64)
        elif schedule == 'jsd':  # 1/T, 1/(T-1), 1/(T-2), ..., 1
            betas = 1. / np.linspace(n_timestep, 1, n_timestep, dtype=np.float64)
        elif schedule == "cosine":
            timesteps = (
                torch.arange(n_timestep + 1, dtype=torch.float64) /
                n_timestep + cosine_s
            )
            alphas = timesteps / (1 + cosine_s) * math.pi / 2
            alphas = torch.cos(alphas).pow(2)
            alphas = alphas / alphas[0]
            betas = 1 - alphas[1:] / alphas[:-1]
            betas = betas.clamp(max=0.999)
        else:
            raise NotImplementedError(schedule)
        return betas

    def set_noise_schedule(self, schedule_opt, device):
        """Set noise schedule for diffusion process"""
        to_torch = partial(torch.tensor, dtype=torch.float32, device=device)
        # VP diffuse coefficients
        betas = self._make_beta_schedule(
            schedule=schedule_opt['schedule'],
            n_timestep=self.num_timesteps,
            linear_start=schedule_opt['linear_start'],
            linear_end=schedule_opt['linear_end'])
        betas = betas.detach().cpu().numpy() if isinstance(betas, torch.Tensor) else betas

        # VP drift related coefficients
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        # calculations for diffusion q(x_t | x_o)
        # β_t
        self.register_buffer('betas', to_torch(betas))
        # ᾱ_t = α_1 * α_2 * ... * α_t
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        # ᾱ_{t-1} = α_1 * α_2 * ... * α_{t-1}
        self.register_buffer('alphas_cumprod_prev', to_torch(alphas_cumprod_prev))
        # √ᾱ_t
        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
        # √(1 - ᾱ_t)
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))
        # 1/√ᾱ_t
        self.register_buffer('sqrt_recip_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod)))
        # √(1/ᾱ_t - 1)
        self.register_buffer('sqrt_recipm1_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod - 1)))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        # --------------------------------------------------------------------
        # Note:
        # The posterior variance (β̃_t) is written in the numerically stable form:
        #
        #     β̃_t = 1 / (1 / (1 - ᾱ_{t-1}) + α_t / β_t)
        #
        # This expression is mathematically equivalent to the standard DDPM formula:
        #
        #     β̃_t = β_t * (1 - ᾱ_{t-1}) / (1 - ᾱ_t)
        #
        # but avoids division by very small values when t is close to 0, where
        # (1 - ᾱ_t) → 0. The stable form prevents NaNs and negative variances,
        # posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        #
        # We take the log of the posterior variance, but β̃_t = 0 at t = 0,
        # which would produce log(0) = -inf and break numerical stability.
        # To avoid NaNs and -inf, we clip β̃_t to a minimum value (1e-20)
        # before taking the logarithm. This keeps the reverse diffusion
        # process stable while preserving the correct variance elsewhere.
        # --------------------------------------------------------------------
        posterior_variance = 1 / (1 / (1 - alphas_cumprod_prev).clip(min=1e-8) + (alphas / betas).clip(min=1e-8))
        self.register_buffer('posterior_variance', to_torch(posterior_variance))
        self.register_buffer('posterior_log_variance_clipped', to_torch(np.log(np.maximum(posterior_variance, 1e-20))))

        # β_t * √ᾱ_{t-1} / (1 - ᾱ_t)
        self.register_buffer('posterior_mean_coef1', to_torch(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        # (1 - ᾱ_{t-1}) * √α_t / (1 - ᾱ_t)
        self.register_buffer('posterior_mean_coef2', to_torch((1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

        # set timesteps for sampling
        if self.solver == 'ddim':
            # ddim_sample_steps can be: int "100", or list "[100, 200, 400]"
            self.timesteps_schedule = self._space_timesteps(self.num_timesteps, self.ddim_sample_steps)
        else:
            self.timesteps_schedule = np.arange(0, self.num_timesteps)

        # For SDEdit: truncate timesteps_schedule to only include steps <= start_t
        if self.x_t_init == 'sdedit':
            self.timesteps_schedule = self.timesteps_schedule[self.timesteps_schedule <= self.start_t]

        # build posterior sampler strategy
        self.score_guidance = self._build_guidance_method()

##############################################################################
# diffusion forward process (q)
##############################################################################
    def _extract_into_tensor(self, a, t, x_shape):
        """Extract values from a 1-D tensor for a batch of indices."""
        b, *_ = t.shape
        out = a.gather(-1, t)
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x_start, t, noise=None):
        """Sample from q(x_t | x_0)"""
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            self._extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            self._extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

##############################################################################
# Calculate loss function for training
##############################################################################
    def p_losses(self, x, t, noise=None):
        """Compute the loss function for diffusion model"""
        # diffusion process q(x_t | x_0)
        if noise is None:
            x_start = x['x0'].to(torch.float32)
            noise = torch.randn(x_start.shape, device=x_start.device, dtype=x_start.dtype)
        x_t = self.q_sample(x_start=x['x0'], t=t, noise=noise)

        # model prediction
        if self.conditional:
            model_output = self.denoiser(torch.cat([x['cond'], x_t], dim=1), t)
        else:
            model_output = self.denoiser(x_t, t)

        # calculate loss
        if self.objective == "pred_eps":
            target = noise
        elif self.objective == "pred_x0":
            target = x['x0']
        loss = nn.functional.mse_loss(target, model_output, reduction='mean')
        return loss

    def forward(self, x):
        """forward process for training"""
        t = torch.randint(0, self.num_timesteps, (x['x0'].size(0),), device=x['x0'].device).long()
        return self.p_losses(x, t)

##############################################################################
# reverse diffusion process (p)
##############################################################################
    def q_posterior(self, x_start, x_t, t):
        """Get the distribution q(x_{t-1} | x_t, x_0)"""
        posterior_mean = (
            self._extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            self._extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = self._extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = self._extract_into_tensor(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def _predict_start_from_noise(self, x_t, t, noise):
        return (
            self._extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
            self._extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def _predict_start_from_score(self, x_t, t, score):
        sqrt_alpha_bar = self._extract_into_tensor(
            self.sqrt_alphas_cumprod, t, x_t.shape
        )
        one_minus_alpha_bar = self._extract_into_tensor(
            self.sqrt_one_minus_alphas_cumprod, t, x_t.shape
        ) ** 2
        x_start = (x_t + one_minus_alpha_bar * score) / sqrt_alpha_bar
        return x_start

    def _predict_score_from_noise(self, x_t, t, noise):
        score = - noise / self._extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return score

    def _predict_score_from_start(self, x_t, t, x_start):
        sqrt_alpha_bar = self._extract_into_tensor(
            self.sqrt_alphas_cumprod, t, x_t.shape
        )
        one_minus_alpha_bar = self._extract_into_tensor(
            self.sqrt_one_minus_alphas_cumprod, t, x_t.shape
        ) ** 2
        score = (sqrt_alpha_bar * x_start - x_t) / one_minus_alpha_bar # Tweedie's formula
        return score

    def _predict_noise_from_start(self, x_t, t, x_start):
        noise = (
            self._extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) *
            (x_t - self._extract_into_tensor(self.sqrt_alphas_cumprod, t, x_t.shape) * x_start)
        )
        return noise

    def _predict_noise_from_score(self, x_t, t, score):
        noise = - self._extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * score
        return noise

    def _make_noise(self, shape, device, repeat=False):
        def repeat_noise(): return torch.randn(
            (1, *shape[1:]), device=device).repeat(shape[0], *((1,) * (len(shape) - 1)))

        def noise(): return torch.randn(shape, device=device)
        return repeat_noise() if repeat else noise()

    def _prepare_data_for_sampling(self, x, num_samples, device):
        """
        Prepare data dictionary for sampling

        This function initializes the starting point x_T and auxiliary data for
        the reverse diffusion process based on the chosen sampling method.

        Args:
            x: Input data dictionary (keys depend on inverse_method and x_t_init):
                - 'y': Observation data (for guided methods: dps, mmps, sdedit)
                - 'cond': Conditioning input (for p(x|y):cond)
                - 'x0': Reference signal for x_t_init='sdedit'
                - 'x_t': Initial x_t

            num_samples: Number of samples to generate

            device: Device to place tensors on (cuda or cpu)

        Returns:
            data_for_sampling: Dictionary containing:
                - 'x_t': Initial tensor at timestep T (shape depends on x_t_init and denoiser)
                - 'cond': Conditioning input (for conditional generation), None otherwise
                - 'y': Reference/observation data (for guided methods), None otherwise

        x_t_init options (orthogonal to inverse_method):
            'noise'  - x_t ~ N(0, I): Random Gaussian noise (default)
            'sdedit' - x_t = q_sample(x0, t=start_t): Noisy x0 (requires x0 in x)

        inverse_method (score guidance):
            'p(x)' - Unconditional Generation:
                - Generates samples from pure noise
                - x_t ~ N(0, I): Random Gaussian noise
                - No conditioning or guidance

            'p(x|y):cond' - Conditional Generation:
                - Generates samples conditioned on input 'cond'
                - x_t ~ N(0, I): Start from noise
                - cond: Conditioning signal (e.g., class label, text embedding, low-res image)
                - Model input: concat([cond, x_t]) at each denoising step

            'p(x|y):sdedit' - SDEdit (Stochastic Differential Editing):
                - Edits/refines a reference 'x0' via partial diffusion
                - x_t = q_sample(x0, t=start_t): Add noise to x0 up to timestep start_t
                - Then denoise from start_t to 0
                - Preserves structure of x0 while allowing controlled edits
                - Note: requires x_t_init='sdedit'

            'p(x|y):dps' - Diffusion Posterior Sampling:
                - Generates samples that match observation 'y' under operator A
                - x_t ~ N(0, I): Start from noise (default)
                - Uses measurement y and observation operator during sampling
                - Guides generation via likelihood score ∇log p(y|x_0)

            'p(x|y):mmps' - Moment Matching Posterior Sampling:
                - Similar to DPS but uses GMRES solver for the cov_y_xt chain
                - x_t ~ N(0, I): Start from noise (default)
                - More stable for certain inverse problems via iterative solver
        """
        if self.opt['model']['1d']:
            img_shape = (num_samples, self.opt['model']['in_channel_1d'])
        elif self.opt['model']['2d']:
            img_shape = (num_samples, self.opt['model']['in_channel_2d'], self.opt['model']['height_2d'], self.opt['model']['width_2d'])

        # x_t initialization (orthogonal to inverse_method / score guidance)
        if self.x_t_init == 'noise':
            x_t = torch.randn(*img_shape, device=device)
        elif self.x_t_init == 'sdedit':
            if x.get('x0') is None:
                raise ValueError("x_t_init='sdedit' requires x['x0'] to be provided in the input dict")
            x_t = self.q_sample(x_start=x['x0'].to(device), t=torch.full((num_samples,), self.start_t, device=device, dtype=torch.long))
        else:
            raise ValueError(f"Unknown x_t_init: '{self.x_t_init}'. Use 'noise', 'sdedit'.")

        # cond and y depend on sample_method (score guidance)
        if self.sample_method == 'p(x)':
            cond = None
            y = x['y'].to(device) if x.get('y') is not None else None
        elif self.sample_method == 'p(x|y):cond':
            cond = x['cond'].to(device)
            y = None
        elif self.sample_method in ['p(x|y):sdedit', 'p(x|y):dps', 'p(x|y):mmps', 'p(x|y):baofen']:
            cond = None
            y = x['y'].to(device) if x.get('y') is not None else None
        else:
            raise ValueError(f"Unknown sample_method: '{self.sample_method}'")

        data_for_sampling = {}
        data_for_sampling['x_t']  = x_t
        data_for_sampling['cond'] = cond
        data_for_sampling['y']    = y
        return data_for_sampling

    def _space_timesteps(self, num_timesteps, section_counts):
        """
        Create timesteps from original diffusion process using non-uniform respacing.

        Supports two formats:
            - int 100:              uniform 100 steps
            - list [100, 200, 400]: non-uniform sections

        For section_counts=[100, 200, 400] with num_timesteps=1000:
            - First section (t=667 to t=1000): 100 steps (coarse, high noise)
            - Second section (t=333 to t=667): 200 steps (medium)
            - Final section (t=0 to t=333): 400 steps (fine, low noise)

        :param num_timesteps: total diffusion steps T
        :param section_counts: int or list of ints
        :return: np.ndarray of timesteps sorted in descending order
        """
        if isinstance(section_counts, int):
            step = num_timesteps // section_counts
            return np.asarray(list(range(0, num_timesteps, step)))

        if isinstance(section_counts, (list, tuple)):
            size_per = num_timesteps // len(section_counts)
            extra = num_timesteps % len(section_counts)
            start_idx = 0
            all_steps = []

            for i, section_count in enumerate(section_counts):
                size = size_per + (1 if i < extra else 0)
                if size < section_count:
                    raise ValueError(
                        f"cannot divide section of {size} steps into {section_count}"
                    )
                if section_count <= 1:
                    frac_stride = 1
                else:
                    frac_stride = (size - 1) / (section_count - 1)
                cur_idx = 0.0
                for _ in range(section_count):
                    all_steps.append(start_idx + round(cur_idx))
                    cur_idx += frac_stride
                start_idx += size

            return np.asarray(sorted(set(all_steps)))

        raise ValueError(f"Invalid section_counts: {section_counts}")

    @torch.no_grad()
    def p_sample(self, x_t, t, t_prev, x_condition, y=None, operator=None, sigma_obs=None, clip_x0_bound=None, x0_std=None, x0_mean=None, mask_score=None):
        """
        Single-step reverse diffusion sampling from timestep t to t-1.

        Supports two sampling approaches:
        1. DDPM (default): Stochastic sampling using q(x_{t-1}|x_t,x_0) parameterized by p(x_{t-1}|x_t, x_0_hat)
        2. DDIM (optional): Deterministic sampling using non-Markovian p(x_{t-1}|x_t)

        Sampling methods:
        - p(x): Unconditional generation
        - p(x|y):cond: Conditional generation (via concatenated input)
        - p(x|y):sdedit: Image editing (starts from noisy observation)
        - p(x|y):dps: Diffusion posterior sampling (measurement-guided generation)
        - p(x|y):mmps: Moment Matching Posterior Sampling (measurement-guided with moment matching)

        Args:
            x_t: Noisy sample at timestep t, shape [B, C, H, W] or [B, C]
            t: Current timestep [B]
            x_condition: Conditional input (if conditional=True)
            y: Observation/measurement (for DPS or SDEdit)
            operator: Observation operator A(x) (for DPS, e.g., downsampling)
            sigma_obs: Observation noise stddev (for DPS)
            clip_x0_bound: Clip x_0 prediction to [-bound, bound] if not None
        """
        b, *_, device = *x_t.shape, x_t.device

        # get model prediction
        if self.conditional:
            model_output = self.denoiser(torch.cat([x_condition, x_t], dim=1), t)
        else:
            model_output = self.denoiser(x_t, t)

        # get predicted x0, eps, score
        if self.objective == "pred_eps":
            x_start_pred = self._predict_start_from_noise(x_t, t=t, noise=model_output)
            score_prior = self._predict_score_from_noise(x_t, t=t, noise=model_output)
            eps = model_output
        elif self.objective == "pred_x0":
            x_start_pred = model_output
            score_prior = self._predict_score_from_start(x_t, t=t, x_start=x_start_pred)
            eps = self._predict_noise_from_start(x_t, t=t, x_start=x_start_pred)

        # posterior sampling via strategy pattern
        extraction_kwargs = {
            'sqrt_recipm1_alphas_cumprod': self.sqrt_recipm1_alphas_cumprod,
            'sqrt_recip_alphas_cumprod': self.sqrt_recip_alphas_cumprod,
            'sqrt_recipm1_alphas_cumprod_prev': self._extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t_prev, x_t.shape),
            'sqrt_recip_alphas_cumprod_prev': self._extract_into_tensor(self.sqrt_recip_alphas_cumprod, t_prev, x_t.shape),
            'alpha_t': self._extract_into_tensor(self.alphas_cumprod, t, x_t.shape),
            'alpha_t_prev': self._extract_into_tensor(self.alphas_cumprod, t_prev, x_t.shape),
        }
        score_like = self.score_guidance.compute_score_like(
            x_t=x_t, t=t, extraction_kwargs=extraction_kwargs,
            objective=self.objective,
            x_condition=x_condition, y=y, operator=operator,
            denoiser=self.denoiser, sigma_obs=sigma_obs,
            clip_x0_bound=clip_x0_bound,
            x0_std=x0_std, x0_mean=x0_mean,
        )

        score = self.score_guidance.compute_combined_score(
            score_prior=score_prior,
            score_like=score_like,
            x0_std=x0_std,
            sigma_obs=sigma_obs,
            mask_score=mask_score,
            t=t,
        )

        # re-compute x0 using combined score and clip denoised x0 if needed
        x_start_pred_prior = self._predict_start_from_score(x_t, t=t, score=score_prior)
        x_start_pred_post  = self._predict_start_from_score(x_t, t=t, score=score      )

        if clip_x0_bound is not None:
            if score_like is not None:
                x_start_pred_post.clamp_(-clip_x0_bound*2, clip_x0_bound*2)
            else:
                x_start_pred_post.clamp_(-clip_x0_bound, clip_x0_bound)

        # reverse diffusion step
        noise = self._make_noise(x_t.shape, device, repeat=False)
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x_t.shape) - 1)))
        if self.solver == 'ddpm':
            model_mean, _, posterior_log_variance = self.q_posterior(x_start=x_start_pred_post, x_t=x_t, t=t)
            model_mean += nonzero_mask * (0.5 * posterior_log_variance).exp() * noise
        elif self.solver == 'ddim':
            # ----------------------------------------------------------------
            # x_{t_prev} = √ᾱ_{t_prev} · x̂_0 + √(1-ᾱ_{t_prev}-σ_t²) · ε_θ + σ_t · ε
            # σ_t = η · √((1-ᾱ_{t_prev})/(1-ᾱ_t)) · √(1-ᾱ_t/ᾱ_{t_prev})
            # ----------------------------------------------------------------
            alpha_t = self._extract_into_tensor(self.alphas_cumprod, t, x_t.shape)
            alpha_t_prev = self._extract_into_tensor(self.alphas_cumprod, t_prev, x_t.shape)
            sigma_t = (
                self.ddim_eta *
                torch.sqrt((1 - alpha_t_prev) / (1 - alpha_t)) *
                torch.sqrt(1 - alpha_t / alpha_t_prev)
            )
            xt_coef = torch.sqrt(1 - alpha_t_prev - sigma_t ** 2)
            model_mean = torch.sqrt(alpha_t_prev) * x_start_pred_post + xt_coef * eps + sigma_t * noise * nonzero_mask

            if (t == 0).all():
                model_mean, _, posterior_log_variance = self.q_posterior(x_start=x_start_pred_post, x_t=x_t, t=t)

        return model_mean

    @torch.no_grad()
    def sample(self,
               x,
               num_samples,
               continuous=False,
               operator=None,
               sigma_obs=None,
               device=None,
               x0_std=None,
               x0_mean=None,
               mask_score=None,
               show_progress_bar=True,
               max_batch_size=None,
               **kwargs):
        """Generate samples from p(x0) using different sampling solvers.

        Args:
            max_batch_size: Maximum samples per batch. If None or >= num_samples,
                           runs in a single batch. If < num_samples, processes
                           samples in chunks to reduce memory usage.
        """
        # Parse x0_std and x0_mean to torch.tensor and move to device
        x0_std  = torch.from_numpy(x0_std).float().to(device)  if x0_std  is not None and not isinstance(x0_std , torch.Tensor) else x0_std
        x0_mean = torch.from_numpy(x0_mean).float().to(device) if x0_mean is not None and not isinstance(x0_mean, torch.Tensor) else x0_mean

        # Extract clip_x0_bound from kwargs (and remove it so it doesn't get passed twice)
        clip_x0_bound = kwargs.pop('clip_x0_bound', self.clip_x0_bound)

        # Determine batching: continuous mode does not support batching (cat of intermediates is ambiguous)
        use_batching = (max_batch_size is not None) and (max_batch_size < num_samples) and not continuous

        if not use_batching:
            return self._sample_single_batch(
                x, num_samples, continuous=continuous,
                operator=operator, sigma_obs=sigma_obs, device=device,
                x0_std=x0_std, x0_mean=x0_mean, mask_score=mask_score,
                show_progress_bar=show_progress_bar,
                clip_x0_bound=clip_x0_bound, **kwargs
            )

        # Batched sampling: process in chunks
        results = []
        for start in range(0, num_samples, max_batch_size):
            end = min(start + max_batch_size, num_samples)
            n_batch = end - start
            if self.p_is_master:
                print(f"  [batch] samples {start}-{end} / {num_samples}")

            x_batch = {k: v[start:end] if v is not None else None
                        for k, v in x.items()}
            out = self._sample_single_batch(
                x_batch, n_batch, continuous=False,
                operator=operator, sigma_obs=sigma_obs, device=device,
                x0_std=x0_std, x0_mean=x0_mean, mask_score=mask_score,
                show_progress_bar=show_progress_bar,
                clip_x0_bound=clip_x0_bound, **kwargs
            )
            results.append(out)

        return torch.cat(results, dim=0)

    @torch.no_grad()
    def _sample_single_batch(self,
               x,
               num_samples,
               continuous=False,
               operator=None,
               sigma_obs=None,
               device=None,
               x0_std=None,
               x0_mean=None,
               mask_score=None,
               show_progress_bar=True,
               clip_x0_bound=None,
               **kwargs):
        """Core sampling loop for a single batch."""
        x = self._prepare_data_for_sampling(x, num_samples, device=device)

        # reset weight_map cache when x0_std changes (new assimilation time)
        if hasattr(self.score_guidance, 'reset_cache'):
            self.score_guidance.reset_cache(x0_std)

        batch_size         = x['x_t'].size(0)
        img                = x['x_t']
        timesteps_schedule = self.timesteps_schedule.tolist() if isinstance(self.timesteps_schedule, np.ndarray) else self.timesteps_schedule
        sample_inter       = max(1, len(timesteps_schedule) // 10)
        ret_img            = img if continuous else None

        pbar_disable = not (self.p_is_master and show_progress_bar)
        pbar         = tqdm.tqdm(reversed(range(len(timesteps_schedule))), desc=f'sampling process[rank:{self.global_rank}]',
                        total=len(timesteps_schedule), leave=self.p_is_master, disable=pbar_disable)

        for i in pbar:
            t_curr        = timesteps_schedule[i]
            t_prev        = timesteps_schedule[i-1] if i > 0 else 0
            t_curr_tensor = torch.full((batch_size,), t_curr, device=device, dtype=torch.long)
            t_prev_tensor = torch.full((batch_size,), t_prev, device=device, dtype=torch.long)

            img = self.p_sample(
                img,
                t_curr_tensor,
                t_prev_tensor,
                x['cond'] if self.conditional else None,
                x['y'] if 'y' in x else None,
                operator=operator,
                sigma_obs=sigma_obs,
                clip_x0_bound=clip_x0_bound,
                x0_std=x0_std,
                x0_mean=x0_mean,
                mask_score=mask_score
            )
            if continuous and i % sample_inter == 0:
                ret_img = torch.cat([ret_img, img], dim=0)
        return ret_img if continuous else img
