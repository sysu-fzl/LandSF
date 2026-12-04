"""
Posterior sampling strategies for diffusion models.

This module implements the strategy pattern for posterior sampling, allowing
different algorithms (DPS, SDEdit, MMPS, unconditional, etc.) to be plugged into
the DDPM sampling loop.

Uses a registry pattern (inspired by MMPS/guided_diffusion/condition_methods.py):
    - @register_score_guidance(name) decorates each Sampler class
    - get_score_guidance(name, opt) factory creates the right instance
    - Adding a new sampler only requires the decorator; no changes to DDPM needed
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any, Type
import math
from functools import partial

import numpy as np
import torch

from .linalg import gmres, cg


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_SCORE_GUIDANCES: Dict[str, Type["ScoreGuidance"]] = {}


def register_score_guidance(name: str):
    """Decorator to register a ScoreGuidance subclass.

    Usage:
        @register_score_guidance('p(x|y):dps')
        class DPSScoreGuidance(ScoreGuidance):
            ...
    """
    def wrapper(cls: Type[ScoreGuidance]) -> Type[ScoreGuidance]:
        if name in _SCORE_GUIDANCES:
            raise NameError(f"ScoreGuidance '{name}' is already registered.")
        _SCORE_GUIDANCES[name] = cls
        return cls
    return wrapper


def get_score_guidance(name: str, opt: dict, p_is_master: bool = True) -> "ScoreGuidance":
    """Factory: create a ScoreGuidance instance by name.

    Each registered class must implement a `from_opt(cls, opt, p_is_master)` classmethod that
    extracts its parameters from the sample section of the config dict.
    """
    if name not in _SCORE_GUIDANCES:
        raise ValueError(
            f"Unknown score guidance '{name}'. "
            f"Available: {list(_SCORE_GUIDANCES.keys())}"
        )
    return _SCORE_GUIDANCES[name].from_opt(opt, p_is_master)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class ScoreGuidance(ABC):
    """Abstract base class for score guidance strategies."""

    def __init__(self, p_is_master: bool = True):
        self.p_is_master = p_is_master

    @classmethod
    def from_opt(cls, opt: dict, p_is_master: bool = True) -> "ScoreGuidance":
        """Create an instance from the full config dict (opt['sample'])."""
        raise NotImplementedError

    def _predict_x0(self, x_t, t, model_output, objective, extraction_kwargs):
        """Predict x0 from noisy input and model output."""
        sqrt_recip_alphas_cumprod_prev = extraction_kwargs['sqrt_recip_alphas_cumprod_prev']
        sqrt_recipm1_alphas_cumprod_prev = extraction_kwargs['sqrt_recipm1_alphas_cumprod_prev']
        if objective == "pred_eps":
            x_0 = (sqrt_recip_alphas_cumprod_prev * x_t - sqrt_recipm1_alphas_cumprod_prev * model_output)
        elif objective == "pred_x0":
            x_0 = model_output
        return x_0

    @abstractmethod
    def compute_score_like(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        extraction_kwargs: dict,
        **kwargs,
    ) -> Optional[torch.Tensor]:
        """
        Compute likelihood score for posterior sampling.

        Returns:
            score_like: likelihood score tensor, or None if not applicable
        """
        pass

    def compute_combined_score(
        self,
        score_prior: torch.Tensor,
        score_like: Optional[torch.Tensor],
        **kwargs,
    ) -> torch.Tensor:
        """
        Combine prior score and likelihood score.

        Default implementation: simple addition.
        """
        if score_like is None:
            return score_prior
        return score_prior + score_like

    def apply_mask_score(
        self,
        score_prior: torch.Tensor,
        score_like: Optional[torch.Tensor],
        mask_score: Optional[torch.Tensor] = None,
    ):
        if score_like is None:
            return score_prior, None
        if mask_score is not None:
            mask = mask_score.unsqueeze(0).unsqueeze(0)
            score_like_masked  = score_like  * mask  # mask applied but not yet scaled
            score_prior_masked = score_prior * mask
        else:
            score_prior_masked = score_prior
            score_like_masked  = score_like

        return score_prior_masked, score_like_masked


# ---------------------------------------------------------------------------
# NoOp — unconditional / conditional (concatenation-based) generation
# ---------------------------------------------------------------------------

@register_score_guidance('p(x)')
@register_score_guidance('p(x|y):cond')
class NoOpScoreGuidance(ScoreGuidance):
    """No-operation guidance for unconditional and concatenation-based conditional generation."""

    @classmethod
    def from_opt(cls, opt: dict, p_is_master: bool = True) -> "NoOpScoreGuidance":
        return cls(p_is_master=p_is_master)

    def __init__(self, p_is_master: bool = True):
        super().__init__(p_is_master=p_is_master)

    def compute_score_like(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        extraction_kwargs: dict,
        **kwargs,
    ) -> Optional[torch.Tensor]:
        return None


# ---------------------------------------------------------------------------
# SDEdit
# ---------------------------------------------------------------------------

@register_score_guidance('p(x|y):sdedit')
class SDEditScoreGuidance(ScoreGuidance):
    """SDEdit guidance — simplified, no likelihood term."""

    @classmethod
    def from_opt(cls, opt: dict, p_is_master: bool = True) -> "SDEditScoreGuidance":
        sdedit_cfg = opt.get('sample', {}).get('sdedit', {})
        start_t    = sdedit_cfg.get('sdedit_start_t', 499)
        return cls(start_t=start_t, p_is_master=p_is_master)

    def __init__(self, start_t: int, p_is_master: bool = True):
        super().__init__(p_is_master=p_is_master)
        self.start_t = start_t

    def compute_score_like(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        extraction_kwargs: dict,
        **kwargs,
    ) -> Optional[torch.Tensor]:
        return None

# ---------------------------------------------------------------------------
# DPS
# ---------------------------------------------------------------------------

@register_score_guidance('p(x|y):dps')
class DPSScoreGuidance(ScoreGuidance):
    """DPS (Diffusion Posterior Sampling) strategy.

    Schemes:
        'A': adj_ratio — balance score_prior and score_like via norm ratio
        'B': adaptive — gamma / ||y_pred - y_obs||
        'C': BaoFen style — gradient w.r.t. x_0_pred (not x_t), likelihood
            scaled by zeta * h(t) with h(t) = 1 - t/(T-1) (time-dependent:
            guidance fades in as t -> 0), then clip the combined score
            norm to gamma
    """

    @classmethod
    def from_opt(cls, opt: dict, p_is_master: bool = True) -> "DPSScoreGuidance":
        dps_cfg = opt.get('sample', {}).get('dps', {})
        return cls(
            gamma=dps_cfg.get('gamma', 1.0),
            zeta=dps_cfg.get('zeta', 1.0),
            scheme=dps_cfg.get('scheme', 'A'),
            score_start_t=dps_cfg.get('score_start_t', dps_cfg.get('dps_threshold', 499)),
            num_timesteps=opt.get('model', {}).get('timesteps', 1000),
            p_is_master=p_is_master,
        )

    def __init__(self, gamma: float, zeta: float = 1.0, scheme: str = 'A', score_start_t: int = 499, num_timesteps: int = 1000, p_is_master: bool = True):
        super().__init__(p_is_master=p_is_master)
        self.gamma = gamma
        self.zeta = zeta
        self.scheme = scheme
        self.score_start_t = score_start_t
        self.num_timesteps = num_timesteps
        self._cached_x0_std = None
        self._cached_weight_map = None
        self._last_err = None  # set by compute_score_like, consumed by scheme B

    def reset_cache(self, x0_std):
        """Reset weight_map cache when x0_std changes (new assimilation time)."""
        self._cached_x0_std = x0_std
        self._cached_weight_map = None

    def compute_score_like(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        extraction_kwargs: dict,
        objective: str = "pred_eps",
        x_condition: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        operator=None,
        denoiser: Optional[torch.nn.Module] = None,
        sigma_obs: float = 0.0,
        clip_x0_bound=None,
        x0_std=None,
        x0_mean=None,
        **kwargs,
    ) -> Optional[torch.Tensor]:
        """Compute DPS likelihood score ∇_{x_t} log p(y|x_0)."""
        if y is None or operator is None or t[0].item() >= self.score_start_t:
            return None

        with torch.enable_grad():
            x_t_temp = x_t.detach().clone().requires_grad_(True)
            if x_condition is not None:
                model_out_temp = denoiser(torch.cat([x_condition, x_t_temp], dim=1), t)
            else:
                model_out_temp = denoiser(x_t_temp, t)
            x_0_pred = self._predict_x0(x_t_temp, t, model_out_temp, objective, extraction_kwargs)
            if clip_x0_bound is not None:
                x_0_pred.clamp_(-clip_x0_bound, clip_x0_bound)

            # Denormalize x_0_pred before applying operator
            if x0_std is not None and x0_mean is not None:
                x_0_denorm = x_0_pred * x0_std + x0_mean
            else:
                x_0_denorm = x_0_pred
            y_pred = operator(x_0_denorm)

            err    = (y - y_pred)
            var    = sigma_obs ** 2
            log_p  = -(err ** 2 / var).sum() / 2

            if self.scheme == 'C':
                # BaoFen style: gradient w.r.t. x_0_pred
                score_like = torch.autograd.grad(log_p, x_0_denorm)[0]
            else:
                # DPS style: gradient w.r.t. x_t
                score_like = torch.autograd.grad(log_p, x_t_temp)[0]

        self._last_err = err.detach()  # for scheme B (gamma/||err||) in compute_combined_score

        return score_like

    @staticmethod
    def _per_sample_norm(t: torch.Tensor) -> torch.Tensor:
        """Per-sample L2 norm: [B, C, H, W] -> [B]."""
        return torch.linalg.vector_norm(t, dim=list(range(1, t.dim())))

    @staticmethod
    def _broadcast_ratio(ratio: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Expand a per-sample [B] ratio so it broadcasts with t ([B, ...])."""
        return ratio[(slice(None),) + (None,) * (t.dim() - 1)]

    def compute_combined_score(
        self,
        score_prior: torch.Tensor,
        score_like: Optional[torch.Tensor],
        t: torch.Tensor,
        x0_std: Optional[torch.Tensor] = None,
        sigma_obs: float = 0.0,
        mask_score: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if score_like is None:
            return score_prior

        score_prior_masked, score_like_masked = self.apply_mask_score(score_prior, score_like, mask_score)

        # per-sample norms (clamped against division blow-up)
        score_like_norm  = self._per_sample_norm(score_like_masked ).clamp(min=1e-8)
        score_prior_norm = self._per_sample_norm(score_prior_masked).clamp(min=1e-2)

        if self.scheme == 'A':
            # match the likelihood norm to the prior norm; optionally weight
            # per channel by x0_std / sigma_obs (observation confidence)
            adj_ratio = score_prior_norm / score_like_norm
            if x0_std is not None and sigma_obs > 0:
                # lazy weight_map cache: recompute only when x0_std changes
                if self._cached_weight_map is None or not torch.equal(self._cached_x0_std, x0_std):
                    self._cached_x0_std = x0_std
                    self._cached_weight_map = x0_std / sigma_obs
                adj_ratio = self._broadcast_ratio(adj_ratio, score_like_masked) * self._cached_weight_map
            else:
                adj_ratio = self._broadcast_ratio(adj_ratio, score_like_masked)
            score_like_scaled = score_like_masked * adj_ratio * self.gamma
        elif self.scheme == 'B':
            # adaptive (Chung et al.): scale likelihood by gamma / ||y_pred - y_obs||
            err = self._last_err  # computed inside compute_score_like
            err_norm = self._per_sample_norm(err).clamp(min=1e-8)
            adj_ratio = self._broadcast_ratio(self.gamma / err_norm, score_like_masked)
            score_like_scaled = score_like_masked * adj_ratio
        elif self.scheme == 'C':
            # BaoFen style: likelihood scaled by zeta * h(t), where
            # h(t) = 1 - t/(T-1) makes the guidance fade in as t -> 0
            # (time-dependent). Prior stays unmasked (matches the reference
            # implementation); the mask only constrains the likelihood term.
            h_t = 1.0 - t.float() / max(self.num_timesteps - 1, 1)
            h_t = self._broadcast_ratio(h_t, score_like_masked)
            score_like_scaled = score_like_masked * self.zeta * h_t
        else:
            raise ValueError(f"Unknown scheme: {self.scheme}. Use 'A', 'B', or 'C'.")

        score = score_prior + score_like_scaled

        if self.scheme == 'C':
            # BaoFen style: clip the combined score norm to gamma
            score_norm = self._per_sample_norm(score).clamp(min=1e-2)
            adj_ratio  = torch.ones_like(score_norm)
            mask_big   = score_norm > self.gamma
            adj_ratio[mask_big] = self.gamma / score_norm[mask_big]
            score = score * self._broadcast_ratio(adj_ratio, score)

        return score


# ---------------------------------------------------------------------------
# MMPS
# ---------------------------------------------------------------------------

@register_score_guidance('p(x|y):mmps')
class MMPSScoreGuidance(ScoreGuidance):
    """MMPS: three schemes for observation-guided posterior sampling.

    Scheme A (JVP-linearized, for nonlinear operators):
        GMRES cov_y_xt chain where the outer A is computed via
        :func:`torch.func.jvp` — J_A(x̂₀)·v.  Correct for nonlinear
        operators.  Requires the operator to be ``torch.func``-compatible
        (``grid_sample`` is **not** supported — use scheme B instead).

    Scheme B (default, direct operator):
        GMRES cov_y_xt chain where the outer A is the operator applied
        directly: A(u).  Valid for **linear** observation operators
        (e.g. grid_sample-based) where J_A·v ≡ A(v).

    Scheme C (variance-inflated DPS):
        DPS-style gradient ∇_{x_t} log p(y|x̂₀) with inflated variance
        γ · (1-α̅_t)/α̅_t.  No GMRES solver needed.

    Solver (scheme A/B only): 'gmres' (default) or 'cg'.  Note that
    cov_y_xt is only guaranteed SPD when the denoiser Jacobian J_{x̂₀→x_t}
    is symmetric; CG may diverge otherwise.
    """

    @classmethod
    def from_opt(cls, opt: dict, p_is_master: bool = True) -> "MMPSScoreGuidance":
        mmps_cfg = opt['sample'].get('mmps', {})
        return cls(
            gamma         = mmps_cfg.get('gamma', 1.0),
            score_start_t = mmps_cfg.get('score_start_t', 499),
            maxiter       = mmps_cfg.get('maxiter', 1),
            scheme        = mmps_cfg.get('scheme', 'A'),
            solver        = mmps_cfg.get('solver', 'gmres'),
            p_is_master   = p_is_master,
        )

    def __init__(self, gamma, score_start_t=499, maxiter=1, scheme='A', solver='gmres', p_is_master=True):
        super().__init__(p_is_master=p_is_master)
        self.gamma = gamma
        self.score_start_t = score_start_t
        self.maxiter = maxiter
        self.scheme = scheme
        self.solver = solver

    def compute_score_like(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        extraction_kwargs: dict,
        objective: str = "pred_eps",
        x_condition: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        operator=None,
        denoiser: Optional[torch.nn.Module] = None,
        sigma_obs: float = 0.0,
        clip_x0_bound=None,
        x0_std=None,
        x0_mean=None,
    ) -> Optional[torch.Tensor]:
        """Compute MMPS likelihood score."""
        if y is None or operator is None or t[0].item() >= self.score_start_t:
            return None

        alpha_t = extraction_kwargs['alpha_t']

        with torch.enable_grad():
            x_t_temp = x_t.detach().clone().requires_grad_(True)
            if x_condition is not None:
                model_out_temp = denoiser(torch.cat([x_condition, x_t_temp], dim=1), t)
            else:
                model_out_temp = denoiser(x_t_temp, t)
            x_0_pred = self._predict_x0(x_t_temp, t, model_out_temp, objective, extraction_kwargs)
            if clip_x0_bound is not None:
                x_0_pred.clamp_(-clip_x0_bound, clip_x0_bound)

            x_0_denorm = x_0_pred * x0_std + x0_mean if x0_mean is not None and x0_std is not None else x_0_pred
            y_hat = operator(x_0_denorm)
            error = y - y_hat

            if self.scheme in ('A', 'B'):
                # ── GMRES cov_y_xt chain ────────────────────────────────
                if self.solver == 'gmres':
                    solve = partial(gmres, maxiter=self.maxiter)
                elif self.solver == 'cg':
                    solve = partial(cg, maxiter=self.maxiter)
                else:
                    raise ValueError(
                        f"Unknown MMPS solver: {self.solver}. Use 'gmres' or 'cg'.")
                var_t = (1 - alpha_t) / torch.sqrt(alpha_t)
                var_y = sigma_obs ** 2

                # At, A_jvp, cov_x_xt all live in the physical (denormed) space.
                # At = (∂A/∂x̂₀_phys)^T · v         (pure J_A^T, no σ_x)
                # cov_x_xt(w) = var_t · (∂x̂₀_phys/∂x_t)^T · w
                #     = var_t · σ_x · (∂x̂₀_norm/∂x_t)^T · w   (σ_x from chain rule)
                def At(v): return torch.autograd.grad(y_hat, x_0_denorm, v, retain_graph=True)[0]
                def cov_x_xt(v): return var_t * torch.autograd.grad(x_0_denorm, x_t_temp, v, retain_graph=True)[0]

                if self.scheme == 'A':
                    # ── JVP-linearized outer A (for nonlinear ops) ──
                    # NOTE: grid_sample does NOT support forward AD
                    def A_jvp(u):
                        _, jvp_val = torch.func.jvp(
                            operator, (x_0_denorm.detach(),), (u,))
                        return jvp_val
                    def cov_y_xt(v): return var_y * v + A_jvp(cov_x_xt(At(v)))
                else:
                    # ── Direct outer A (default, for linear ops) ──
                    # J_A·v ≡ A(v) holds for linear operators
                    def cov_y_xt(v): return var_y * v + operator(cov_x_xt(At(v)))

                grad = solve(A=cov_y_xt, b=error.double())
                grad = At(grad)
                score_like = self.gamma * torch.autograd.grad(x_0_denorm, x_t_temp, grad, retain_graph=True)[0]

            elif self.scheme == 'C':
                # ── Scheme C: DPS-style with variance inflation ──────────
                # var = σ²_obs + γ · (1-α̅_t)/α̅_t
                sigma_ratio_sq = (1.0 - alpha_t) / alpha_t
                var = sigma_obs ** 2 + self.gamma * sigma_ratio_sq
                log_p = -(error ** 2 / var).sum() / 2
                score_like = torch.autograd.grad(log_p, x_t_temp)[0]

            else:
                raise ValueError(f"Unknown MMPS scheme: {self.scheme}. Use 'A', 'B', or 'C'.")

        return score_like

    def compute_combined_score(
        self,
        score_prior: torch.Tensor,
        score_like: Optional[torch.Tensor],
        mask_score: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if score_like is None:
            return score_prior

        score_prior_masked, score_like_masked = self.apply_mask_score(score_prior, score_like, mask_score)

        score = score_prior + score_like_masked

        return score
