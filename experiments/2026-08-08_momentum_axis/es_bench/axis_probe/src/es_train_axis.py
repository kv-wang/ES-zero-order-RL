#!/usr/bin/env python
"""ES trainer with vanilla sampling, base-axis probes and momentum tilt.

  --variant momentum : N Gaussian members, commit the accumulated momentum.
  --variant baseaxis : 4 probe members along theta0 - theta_t + (N-4) Gaussian.
                       Byte-equivalent to 2026-07-23 base_axis_probe.       [baseline 1]
  --variant vanilla  : N Gaussian members, nothing else.                    [baseline 0]
  --variant tilt : add Gaussian variance along the momentum axis.
  --variant three_point_tilt : three momentum-axis probes set the current population's λ.
  --variant regression_tilt : fit the current population's raw rewards to set the next λ.
  --variant momentum_cosine_tilt : larger cos(m_t, m_{t-1}) gives larger κ and λ.

Vanilla and momentum draw the same member seeds given the same population seed.
Momentum accumulates m <- beta*m + Delta and rescales the committed step to ||Delta||.

Base-axis probe coefficient
---------------------------
A Gaussian member perturbs by p_i = sigma*eps_i and contributes (alpha/N)*z_i*eps_i, i.e.
(alpha/(N*sigma)) * z_i * p_i. Applying the same rule to a probe member whose perturbation is
c*v for a signed scalar c gives, after the antithetic pair cancels the pool mean,

    Delta_probe = (alpha/(N*sigma)) * sum_k a_k * scale * (z_k+ - z_k-) * v
    member coef = sign * a_k * scale

Base-axis probes use scale = 1. A radius of 1 reaches theta0 exactly.

Deliberately NOT changed from the 2026-07-23 implementation:
  - a1, a2 drawn i.i.d. (they can collide; both radii are logged so this is measurable)
  - probe members are skipped, not zeroed, below the activation gate (population composition
    changes at the gate; `use_probe` is logged every step)
  - binary reward, no continuous tiebreaker (~67% of pairs tie at B=8)

Training diagnostics:
  - per-member fitness / z / seeds in the JSONL (the 07-23 trainer logged aggregates only,
    which made every post-hoc reanalysis impossible)
  - signed_disp_frac = signed_disp / axis_norm (the raw cum_disp is not comparable across
    steps because ||axis|| grows during training)
  - correct_bits: per-member per-question correctness as a bitmask (added 2026-08-10).
    Without it split-half Spearman cannot be computed, and the 2026-08-09 run therefore
    could not say whether MATH L3-5 carries any extractable member-ranking signal --
    the very question that would explain its null results.

The 2026-08-09 run of this trainer used the pre-fix \\boxed extractor and its results are
archived under axis_probe/archive_pre_extractor_fix_20260809/. See EXTRACTOR_BUG_REPORT.md.
"""
from __future__ import annotations
import argparse, json, math, os, random, re, sys, time
from pathlib import Path
from typing import NamedTuple
import numpy as np


def kappa_to_lambda(kappa: float, d: float) -> float:
    """λ = sqrt(κ·d/(1-κ)). Caps κ→1 to avoid overflow."""
    kappa = float(kappa)
    if kappa <= 0.0:
        return 0.0
    if kappa >= 0.9999:
        return 100.0
    return math.sqrt(kappa * d / (1.0 - kappa))


def lambda_to_kappa(lam: float, d: float) -> float:
    """κ = λ²/(d+λ²), inverse of kappa_to_lambda for finite λ."""
    lam = float(lam)
    if lam <= 0.0:
        return 0.0
    lam2 = lam * lam
    return lam2 / (d + lam2)


def tilt_cosine_lambda(step: int, num_steps: int, lam_max: float, lam_min: float) -> float:
    """Cosine decay of λ from lam_max (step 0) to lam_min (final step).

    λ(t) = λ_min + ½(λ_max-λ_min)(1 + cos(π·t/(T-1))), matching common LR cosine schedules.
    """
    if num_steps <= 1:
        return float(lam_min)
    progress = step / (num_steps - 1)  # 0 at first step, 1 at last
    progress = min(1.0, max(0.0, progress))
    return lam_min + 0.5 * (lam_max - lam_min) * (1.0 + math.cos(math.pi * progress))


def tilt_half_vanilla_kappa(step: int, num_steps: int, kappa0: float, switch_frac: float = 0.5) -> float:
    """Piecewise schedule: κ=κ0 for the first switch_frac of steps, then κ=0 (vanilla ES).

    With num_steps=100 and switch_frac=0.5: steps 0..49 use tilt, steps 50..99 use vanilla.
    """
    if num_steps <= 0:
        return 0.0
    switch_frac = min(1.0, max(0.0, float(switch_frac)))
    switch_step = int(num_steps * switch_frac)  # first step that is vanilla
    return float(kappa0) if step < switch_step else 0.0


def tilt_zeta(seed: int) -> float:
    """ζ_i for member seed i -- the same draw AxisWorker.es_set_tilt_member makes (CPU gen, seed+1)."""
    import torch
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 1)
    return torch.randn(1, generator=gen).item()


def tilt_momentum_signal(z, zetas):
    """Pearson corr(z_i, ζ_i): does pushing a member along +m̂ raise its fitness?

    Member i is displaced along m̂ by λσζ_i, so with N members this regresses fitness on that
    displacement -- a direct, per-step read of the momentum direction's usefulness. Chosen over
    cos(Δ_{t-1}, Δ_{t-2}): at d≈3e9 the Gaussian parts of two updates are orthogonal to ~1/√d,
    and once tilt is on that cosine mostly measures the tilt term itself, i.e. κ feeding back
    on κ. Returns None when either side has no spread (all members tied, or N<3).
    """
    z = np.asarray(z, dtype=np.float64)
    zt = np.asarray(zetas, dtype=np.float64)
    if len(z) < 3 or z.std() < 1e-12 or zt.std() < 1e-12:
        return None
    return float(np.corrcoef(z, zt)[0, 1])


def tilt_adaptive_kappa(signal, kappa_max: float, kappa_min: float, lo: float, hi: float,
                        invert: bool = False) -> float:
    """Linear clipped map from the momentum signal to κ.

    Default (decreasing): signal<=lo -> κ_max, signal>=hi -> κ_min. A strong positive signal
    (momentum already pays off) pulls the sampler back toward isotropic; a weak or negative
    one concentrates it on m̂.
    invert=True (increasing): signal<=lo -> κ_min, signal>=hi -> κ_max -- a direction that
    pays off gets MORE of the sampling budget.
    No signal yet -> κ_max in both modes, so the first tilted step is identical and the two
    arms diverge only once the map first acts.
    """
    if signal is None:
        return float(kappa_max)
    frac = ((signal - lo) if invert else (hi - signal)) / (hi - lo)
    frac = min(1.0, max(0.0, frac))
    return float(kappa_min + (kappa_max - kappa_min) * frac)


def momentum_cosine_signal(worker_results):
    """Global cosine from shard-local pre/post momentum statistics; zero norms are undefined."""
    old_sq = sum(r["momentum_old_sq"] for r in worker_results)
    new_sq = sum(r["momentum_new_sq"] for r in worker_results)
    dot = sum(r["momentum_dot"] for r in worker_results)
    if old_sq <= 0 or new_sq <= 0:
        return None
    return max(-1.0, min(1.0, dot / (math.sqrt(old_sq) * math.sqrt(new_sq))))


def momentum_cosine_kappa(signal, kappa_max, kappa_min, lo=0.0, hi=1.0):
    """Increasing clipped map; start at the floor until two nonzero momenta exist."""
    if signal is None:
        return float(kappa_min)
    return tilt_adaptive_kappa(signal, kappa_max, kappa_min, lo, hi, invert=True)


class AxisEstimate(NamedTuple):
    slope: float             # magnitude of the axis derivative
    curvature: float         # magnitude of the center's axis curvature
    noise_std: float         # residual standard deviation in fitness units


def axis_schedule_estimate(fitness, zetas, lam: float, sigma: float):
    """Estimate scalar moments using the worker's extra Gaussian draw, before z-scoring."""
    n = len(fitness)
    if n < 3 or lam <= 0 or sigma <= 0:
        return None
    mean = float(np.mean(fitness))
    linear = quadratic = squared = 0.0
    for score, zeta in zip(fitness, zetas, strict=True):
        centered = float(score) - mean
        squared += centered * centered
        linear += centered * zeta
        quadratic += centered * (zeta * zeta - 1)
    linear /= n - 1
    quadratic /= n - 1
    variance = squared / (n - 1)
    # Screen a covariance at roughly sqrt(2) null standard errors.
    if not math.isfinite(variance) or variance <= 1e-16 or linear * linear <= 2 * variance / (n - 1):
        return None
    axis_scale = sigma * lam
    slope = abs(linear) / axis_scale
    curvature = abs(quadratic) / (axis_scale * axis_scale)
    noise_var = variance - (1 + lam * lam) * (sigma * slope) ** 2
    return AxisEstimate(slope, curvature, math.sqrt(max(0.0, noise_var)))


def axis_schedule_lambda(estimate, n, sigma, alpha, max_lambda, active_step):
    """Score two axis variances against vanilla. Occasionally measure the axis again."""
    candidates = (max_lambda / math.sqrt(2), max_lambda)
    if estimate is None:
        return candidates[0] if active_step >= 0 and active_step % 8 == 0 else 0.0
    slope, curvature, noise_std = estimate
    noise_ratio = (noise_std / (sigma * slope)) ** 2
    mean_chi = math.sqrt(2 / n) * math.exp(math.lgamma(n / 2) - math.lgamma((n - 1) / 2))

    def reference(k):
        signal = math.sqrt(k / (k + noise_ratio))
        second = (1 + (n - 2) * signal ** 2) / n
        error = 1 - 2 * k * signal + (k / mean_chi) ** 2 * second
        progress = math.sqrt(k) * signal * mean_chi
        return error, progress, k * second

    base_error, base_progress, base_second = reference(1.0)
    best_gain = best_lambda = 0.0
    for lam in candidates:
        error, progress, second = reference(1 + lam * lam)
        gain = progress - base_progress - alpha * curvature * (second + base_second) / (2 * slope)
        if error < base_error and gain > best_gain:
            best_gain, best_lambda = gain, lam
    return best_lambda


class RegressionFit(NamedTuple):
    slope: float           # signed loss derivative
    curvature: float       # signed loss curvature
    residual_std: float    # unexplained reward variation
    alignment: float       # bounded proxy for squared gradient alignment


def fit_regression_tilt(fitness, zetas, sigma, lam):
    """OLS on 1, ζ, ζ²-1. The supplied λ and σ must be those used to query these scores."""
    n = len(fitness)
    if lam <= 0 or sigma <= 0 or n < 4 or np.ptp(fitness) == 0:
        return None
    zeta = np.fromiter(zetas, dtype=np.float64, count=n)
    design = np.column_stack((np.ones(n), zeta, zeta**2 - 1))
    # Center first to preserve precision when all rewards share a large offset.
    loss = np.mean(fitness) - np.asarray(fitness, dtype=np.float64)
    coef, residuals, rank, _ = np.linalg.lstsq(design, loss, rcond=1e-8)
    if rank < 3:
        return None
    scale = sigma * lam
    slope = float(coef[1]) / scale
    curvature = 2 * float(coef[2]) / scale**2
    residual_std = math.sqrt(float(residuals[0]) / (n - 3))
    # In the linear Gaussian model residual_std / σ estimates ||g||, including
    # the base Gaussian component along p. Evaluation noise attenuates alignment.
    combined = math.hypot(slope, residual_std / sigma)
    alignment = (slope / combined)**2 if combined > 0 else 0.0
    return RegressionFit(slope, curvature, residual_std, alignment)


def regression_tilt_lambda(alignment, abs_curvature, h_ref, lam_min, lam_max):
    return lam_min + (lam_max - lam_min) * math.sqrt(alignment / (1 + abs_curvature / h_ref))


class ThreePointProbe(NamedTuple):
    reward_center: float
    reward_plus: float
    reward_minus: float
    slope: float
    curvature: float
    alignment: float
    lam: float
    tokens: int


def measure_three_point_tilt(llm, evaluate, mom_norm, delta, grad_scale, curvature_scale, max_lambda):
    """Measure on one prompt batch. Finite differences use loss = -reward."""
    # At step entry the live weights are the committed base. Each axis RPC reads that base.
    center, tokens, _ = evaluate()
    try:
        llm.collective_rpc("es_set_axis_member", args=(delta / mom_norm, "mom"))
        plus, plus_tokens, _ = evaluate()
        llm.collective_rpc("es_set_axis_member", args=(-delta / mom_norm, "mom"))
        minus, minus_tokens, _ = evaluate()
    finally:
        llm.collective_rpc("es_restore_base")
    if not all(math.isfinite(value) for value in (center, plus, minus)):
        raise ValueError("three_point_tilt received a non-finite probe reward")
    slope = (minus - plus) / (2 * delta)
    curvature = ((center - plus) + (center - minus)) / delta**2
    # Bounded, monotone transform of the estimated squared cosine. A lagged
    # gradient scale lets this generation use its own slope before N new queries.
    alignment = (abs(slope) / math.hypot(slope, grad_scale)) ** 2
    lam = max_lambda * math.sqrt(alignment / (1 + abs(curvature) / curvature_scale))
    return ThreePointProbe(center, plus, minus, slope, curvature, alignment, lam,
                           tokens + plus_tokens + minus_tokens)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["momentum", "baseaxis", "vanilla", "tilt", "three_point_tilt",
                                          "regression_tilt", "momentum_cosine_tilt"],
                   required=True)
    p.add_argument("--population_size", type=int, required=True)
    p.add_argument("--num_steps", type=int, default=None)
    p.add_argument("--pop_seed", type=int, default=0)
    p.add_argument("--gpu", type=str, default="0",
                   help="GPU id(s): single '0' or comma-separated '0,1' for tensor parallelism")
    p.add_argument("--tensor_parallel_size", type=int, default=1,
                   help="number of GPUs for tensor parallelism (must match --gpu count)")
    p.add_argument("--a_max", type=float, default=1.0)
    p.add_argument("--anchor_threshold", type=float, default=1.0,
                   help="baseaxis only: min ||theta0-theta_t|| to activate probes")
    p.add_argument("--mom_beta", type=float, default=0.9,
                   help="momentum only: decay in m = beta*m + Delta")
    p.add_argument("--mom_warmup", type=int, default=1,
                   help="momentum only: steps that build momentum while committing the current ES "
                        "increment. Default 1 commits the vanilla increment on the first step.")
    # --- tilt variant: rank-one momentum tilt for ALL members ---
    p.add_argument("--tilt_kappa", type=float, default=0.0,
                   help="tilt only: energy fraction in momentum direction. 0=vanilla, 0.2 typical. "
                        "Perturbation covariance C = σ²(I + λ²·m̂·m̂ᵀ) where λ=sqrt(κ·d/(1-κ)). "
                        "κ=0 disables tilt (pure Gaussian ES), κ→1 collapses to 1D. "
                        "With --tilt_lambda_cosine this is the INITIAL κ (maps to λ_max). "
                        "With --tilt_half_vanilla this is κ for the first half of steps.")
    p.add_argument("--tilt_kappa_end", type=float, default=0.0,
                   help="tilt only: final energy fraction when --tilt_lambda_cosine is set "
                        "(maps to λ_min). Default 0 = anneal to vanilla ES.")
    p.add_argument("--tilt_lambda_cosine", action="store_true",
                   help="tilt only: cosine-decay λ from λ(κ=tilt_kappa) to λ(κ=tilt_kappa_end) "
                        "over num_steps, then set κ=λ²/(d+λ²) each step. Prefer this over "
                        "cosine on κ itself (κ↔λ is nonlinear). Mutually exclusive with "
                        "--tilt_half_vanilla.")
    p.add_argument("--tilt_half_vanilla", action="store_true",
                   help="tilt only: use κ=tilt_kappa for the first --tilt_switch_frac of steps, "
                        "then κ=0 (vanilla ES) for the remainder. Mutually exclusive with "
                        "--tilt_lambda_cosine.")
    p.add_argument("--tilt_switch_frac", type=float, default=0.5,
                   help="tilt only: with --tilt_half_vanilla, fraction of steps that use tilt "
                        "before switching to vanilla. Default 0.5 = first half.")
    p.add_argument("--tilt_adaptive", action="store_true",
                   help="tilt only: set κ each step from the previous tilted step's "
                        "corr(z_i, ζ_i) -- how well fitness tracks each member's displacement "
                        "along m̂. κ = κ_min + (κ_max-κ_min)·clip((hi-c)/(hi-lo), 0, 1), with "
                        "κ_max = --tilt_kappa. Higher corr -> smaller κ (closer to isotropic). "
                        "Mutually exclusive with --tilt_lambda_cosine and --tilt_half_vanilla.")
    p.add_argument("--tilt_adapt_invert", action="store_true",
                   help="tilt only, with --tilt_adaptive: reverse the map so higher corr -> "
                        "LARGER κ (more anisotropic). κ = κ_min + (κ_max-κ_min)·clip((c-lo)/(hi-lo), 0, 1).")
    p.add_argument("--momentum_cosine_lo", type=float, default=0.0,
                   help="momentum_cosine_tilt: cosine at which κ reaches --tilt_kappa_min")
    p.add_argument("--momentum_cosine_hi", type=float, default=1.0,
                   help="momentum_cosine_tilt: cosine at which κ reaches --tilt_kappa")
    p.add_argument("--scaled_momentum_update", action="store_true",
                   help="momentum_cosine_tilt only: after tilt warmup, scale the momentum step "
                        "to the L2 norm of the current tilted ES increment")
    p.add_argument("--swanlab", action="store_true",
                   help="log per-step training metrics and intermediate evaluation accuracy to SwanLab")
    p.add_argument("--swanlab_project",
                   help="SwanLab project name, defaults to model size and dataset (e.g. 3b-countdown)")
    p.add_argument("--swanlab_workspace", default=None,
                   help="SwanLab workspace or username, if needed by the account")
    p.add_argument("--swanlab_experiment",
                   help="SwanLab run name, defaults to the training method (e.g. momentum-cosine-tilt)")
    p.add_argument("--tilt_kappa_min", type=float, default=0.01,
                   help="tilt only: floor of the adaptive κ. Keep it > 0: at κ=0 members carry "
                        "no m̂ component, corr(z, ζ) becomes pure noise and κ random-walks.")
    p.add_argument("--tilt_adapt_lo", type=float, default=0.0,
                   help="tilt only: corr at or below which adaptive κ = κ_max")
    p.add_argument("--tilt_adapt_hi", type=float, default=0.5,
                   help="tilt only: corr at or above which adaptive κ = κ_min. Under the null "
                        "(m̂ irrelevant) corr over N=30 members has sd ≈ 1/√29 ≈ 0.19.")
    p.add_argument("--tilt_mom_beta", type=float, default=0.9,
                   help="tilt only: EMA decay for momentum buffer m = β·m + Δ")
    p.add_argument("--tilt_axis_schedule", type=float, metavar="MAX_LAMBDA",
                   help="tilt only: select λ from current axis-model error and descent estimates. "
                        "Uses MAX_LAMBDA directly and supersedes the fixed κ setting.")
    p.add_argument("--three_point_delta", type=float, help="Probe radius in unit momentum coordinates "
                   "(default: initial sigma * sqrt(parameter count)).")
    p.add_argument("--three_point_lambda_max", type=float, default=1.0, help="Cap on three-point tilt λ.")
    p.add_argument("--three_point_h_ref", type=float, help="Positive curvature reference, in loss/length² "
                   "(default: 1 / (batch_size * delta²)).")
    p.add_argument("--regression_lambda_min", type=float, default=0.5,
                   help="Positive exploration floor and first active λ for regression_tilt.")
    p.add_argument("--regression_lambda_max", type=float, default=2.0, help="Upper limit on regression tilt λ.")
    p.add_argument("--regression_h_ref", type=float, help="Curvature scale in loss/length² "
                   "(default: 1 / (batch_size * (initial_sigma * regression_lambda_max)²)).")
    p.add_argument("--regression_decay", type=float, default=0.8,
                   help="EMA history weight for alignment and absolute curvature in regression_tilt.")
    p.add_argument("--tilt_warmup", type=int, default=1,
                   help="tilt only: steps of vanilla ES before tilt activates (m needs history)")
    # --- adaptive sigma (2026-08-10): sigma scales WITH the ES gradient norm ---
    p.add_argument("--sigma_adapt", action="store_true",
                   help="scale sigma with the ES gradient norm. alpha is left untouched.")
    p.add_argument("--sigma_adapt_gain", type=float, default=1.0,
                   help="exponent on the gradient-norm ratio; 1.0 = proportional")
    p.add_argument("--sigma_adapt_clip", type=float, default=2.0,
                   help="sigma is confined to [sigma0/clip, sigma0*clip]")
    p.add_argument("--sigma_adapt_ema", type=float, default=0.9,
                   help="EMA decay on fitness_std; smooths the ~17%% zero-update steps")
    p.add_argument("--sigma_adapt_warmup", type=int, default=10,
                   help="steps at sigma0 used to calibrate the reference gradient norm")
    # --- continuous reward (2026-09-13): format+answer instead of binary correctness ---
    p.add_argument("--continuous_reward", action="store_true",
                   help="countdown only: use 0.1×format + answer ∈ [0,1.1] instead of binary {0,1}. "
                        "Provides finer gradient signal when correctness is sparse.")
    p.add_argument("--kl", action="store_true")
    p.add_argument("--eval_final", action="store_true")
    p.add_argument("--eval_interval", type=int, default=None,
                   help="Evaluate every N steps during training. None = no intermediate eval.")
    p.add_argument("--gpu_mem_util", type=float, default=0.85,
                   help="vLLM gpu_memory_utilization. Peak-memory numbers are NOT comparable "
                        "across different values of this: vLLM sizes the KV cache to fill the "
                        "budget, so the measured peak reflects the setting, not the requirement. "
                        "Set it equal to the GRPO arm's rollout.gpu_memory_utilization (0.5) "
                        "before comparing the two methods.")
    p.add_argument("--eval_cap", type=int, default=300)
    # Countdown needs a different data source, prompt form (raw `context`, no chat template)
    # and reward (countdown_task.answer_reward_function), but the SAME ES loop -- so it is a
    # data/reward switch here, not a second trainer. B/sigma/alpha become overridable because
    # the countdown battery runs at N=30 B=100, not the math defaults N=16 B=8.
    p.add_argument("--dataset", default=None, help="default: config.DATASET; 'countdown' switches task")
    p.add_argument("--batch", type=int, default=None, help="B, prompts per member; default config.BATCH_SIZE")
    p.add_argument("--mini_batch", type=int, default=None,
                   help="vLLM generate chunk size; default config.MINI_BATCH_SIZE")
    p.add_argument("--sigma", type=float, default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--max_tokens", type=int, default=None)
    p.add_argument("--out_prefix", required=True)
    return p.parse_args()


def main():
    a = parse_args()
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))  # try folder
    sys.path.insert(0, HERE)
    import config as C

    N = a.population_size
    num_steps = a.num_steps or C.NUM_STEPS
    momentum = a.variant == "momentum"
    which = "base" if a.variant == "baseaxis" else None
    three_point = a.variant == "three_point_tilt"
    regression = a.variant == "regression_tilt"
    cosine_tilt = a.variant == "momentum_cosine_tilt"
    if a.scaled_momentum_update and not cosine_tilt:
        raise SystemExit("--scaled_momentum_update requires --variant momentum_cosine_tilt")
    tilt_variant = a.variant == "tilt" or three_point or regression or cosine_tilt
    axis_schedule = a.tilt_axis_schedule is not None
    if cosine_tilt:
        if (axis_schedule or a.tilt_adaptive or a.tilt_adapt_invert or a.tilt_half_vanilla
                or a.tilt_lambda_cosine or a.tilt_kappa_end != 0):
            raise SystemExit("momentum_cosine_tilt controls κ; omit other tilt schedules")
        if not (0 <= a.tilt_kappa_min < a.tilt_kappa < 0.9999
                and -1 <= a.momentum_cosine_lo < a.momentum_cosine_hi <= 1
                and 0 <= a.tilt_mom_beta < 1 and a.tilt_warmup >= 0):
            raise SystemExit("momentum_cosine_tilt needs 0 <= κ_min < κ_max < 0.9999, "
                             "-1 <= cosine_lo < cosine_hi <= 1, 0 <= beta < 1 and warmup >= 0")
    if regression:
        if (axis_schedule or a.tilt_adaptive or a.tilt_half_vanilla or a.tilt_lambda_cosine
                or a.tilt_kappa != 0 or a.tilt_kappa_end != 0):
            raise SystemExit("regression_tilt controls λ directly; omit other tilt schedules and κ")
        if not (N >= 4 and 0 < a.regression_lambda_min < a.regression_lambda_max < math.inf
                and 0 <= a.regression_decay < 1):
            raise SystemExit("regression_tilt needs N >= 4, 0 < λ_min < λ_max < infinity and 0 <= decay < 1")
        if a.regression_h_ref is not None and not 0 < a.regression_h_ref < math.inf:
            raise SystemExit("--regression_h_ref must be positive and finite")
    if three_point:
        if (axis_schedule or a.tilt_adaptive or a.tilt_half_vanilla or a.tilt_lambda_cosine
                or a.tilt_kappa != 0 or a.tilt_kappa_end != 0):
            raise SystemExit("three_point_tilt sets λ directly; omit additional tilt schedules and κ")
        scales = [a.three_point_lambda_max, a.three_point_delta, a.three_point_h_ref]
        if any(x is not None and (not math.isfinite(x) or x <= 0) for x in scales) or N < 2:
            raise SystemExit("three_point_tilt needs N >= 2 and finite, positive probe scales and λ cap")
    if axis_schedule and (not tilt_variant or N < 3 or not math.isfinite(a.tilt_axis_schedule)
                          or a.tilt_axis_schedule <= 0):
        raise SystemExit("--tilt_axis_schedule needs --variant tilt, N >= 3 and positive finite MAX_LAMBDA")
    if axis_schedule and (a.tilt_adaptive or a.tilt_half_vanilla or a.tilt_lambda_cosine):
        raise SystemExit("--tilt_axis_schedule is exclusive with the other tilt schedules")
    if momentum and (N < 1 or a.mom_warmup < 0 or not 0 <= a.mom_beta < 1):
        raise SystemExit("momentum needs N >= 1, mom_warmup >= 0 and 0 <= mom_beta < 1")
    if which == "base" and N <= 4:
        raise SystemExit(f"{a.variant} needs N>4 (4 probe members + >=1 Gaussian)")
    if a.tilt_lambda_cosine and a.tilt_half_vanilla:
        raise SystemExit("--tilt_lambda_cosine and --tilt_half_vanilla are mutually exclusive")
    if a.tilt_half_vanilla and not (0.0 < a.tilt_switch_frac <= 1.0):
        raise SystemExit("--tilt_switch_frac must be in (0, 1]")
    if a.tilt_adapt_invert and not a.tilt_adaptive:
        raise SystemExit("--tilt_adapt_invert requires --tilt_adaptive")
    if a.tilt_adaptive and (a.tilt_lambda_cosine or a.tilt_half_vanilla):
        raise SystemExit("--tilt_adaptive excludes --tilt_lambda_cosine and --tilt_half_vanilla")
    if a.tilt_adaptive and not (0.0 <= a.tilt_kappa_min <= a.tilt_kappa < 1.0):
        raise SystemExit("--tilt_adaptive needs 0 <= --tilt_kappa_min <= --tilt_kappa < 1")
    if a.tilt_adaptive and not a.tilt_adapt_lo < a.tilt_adapt_hi:
        raise SystemExit("--tilt_adapt_lo must be < --tilt_adapt_hi")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_DATASETS_CACHE", "/home/hyin66/.cache/hf_datasets")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from es_bench.shared_reward import math_reward
    from es_bench import data_math

    dataset = a.dataset or C.DATASET
    B = a.batch or C.BATCH_SIZE
    mini_batch = a.mini_batch or getattr(C, "MINI_BATCH_SIZE", B)
    sigma = a.sigma if a.sigma is not None else C.SIGMA
    alpha = a.alpha if a.alpha is not None else C.ALPHA
    max_tokens = a.max_tokens or C.MAX_TOKENS
    warmup = C.WARMUP
    tok = AutoTokenizer.from_pretrained(C.MODEL)

    swanlab = None
    if a.swanlab:
        try:
            import swanlab as swanlab_module
        except ImportError as exc:
            raise SystemExit("SwanLab logging requested, but the `swanlab` package is not installed") from exc
        swanlab = swanlab_module
        swanlab_config = {
            "variant": a.variant, "model": C.MODEL, "dataset": dataset,
            "population_size": N, "pop_seed": a.pop_seed, "batch_size": B,
            "num_steps": num_steps, "sigma": sigma, "alpha": alpha,
            "tilt_kappa_min": a.tilt_kappa_min, "tilt_kappa_max": a.tilt_kappa,
            "momentum_cosine_lo": a.momentum_cosine_lo,
            "momentum_cosine_hi": a.momentum_cosine_hi,
            "tilt_momentum_beta": a.tilt_mom_beta,
            "tilt_warmup": a.tilt_warmup,
            "scaled_momentum_update": a.scaled_momentum_update,
        }
        model_size = re.search(r"(?:^|[-_])(\d+(?:\.\d+)?b)(?=$|[-_])", Path(C.MODEL).name.lower())
        default_project = f"{model_size[1]}-{dataset}" if model_size else dataset
        method = a.variant.replace("_", "-")
        if a.variant == "tilt":
            if axis_schedule:
                method = "tilt-axis-schedule"
            elif a.tilt_lambda_cosine:
                method = "tilt-lambda-cosine"
            elif a.tilt_half_vanilla:
                method = "tilt-half-vanilla"
            elif a.tilt_adaptive:
                method = "tilt-adapt-inverse" if a.tilt_adapt_invert else "tilt-adapt"
        swanlab_kwargs = {
            "project": a.swanlab_project or default_project,
            "experiment_name": a.swanlab_experiment or method,
            "config": swanlab_config,
        }
        if a.swanlab_workspace:
            swanlab_kwargs["workspace"] = a.swanlab_workspace
        swanlab.init(**swanlab_kwargs)

    def eval_swanlab_metrics(eval_result, prefix):
        metrics = {}
        scalar_metrics = ("accuracy", "extract_rate", "headroom", "primary_L3_5_accuracy")
        for dataset_name, values in eval_result.items():
            if not isinstance(values, dict):
                continue
            for metric_name in scalar_metrics:
                value = values.get(metric_name)
                if isinstance(value, (int, float)):
                    metrics[f"{prefix}/{dataset_name}_{metric_name}"] = value
            for level, accuracy in values.get("per_level_accuracy", {}).items():
                if isinstance(accuracy, (int, float)):
                    metrics[f"{prefix}/{dataset_name}_level_{level}_accuracy"] = accuracy
        return metrics

    # Same switch as 07-24's es_train_fullparam.py, so the two trainers agree on what
    # "countdown" means: rows [300:] of countdown.json (the first 300 are the pinned eval
    # slice, so train and eval are disjoint by construction), the dataset's own raw `context`
    # as the prompt -- NO chat template, matching the original ES setup and the eval path --
    # and the countdown_task reward. By default this is binary answer_reward_function (0/1);
    # --continuous_reward switches to 0.1×format + answer ∈ [0,1.1].
    if dataset == "countdown":
        from es_bench import data_countdown as dc
        train, _ = dc.load_split()
        mk_prompt = lambda r: r["context"]
        if a.continuous_reward:
            row_reward = lambda text, r: dc.reward_continuous(text, r)
        else:
            row_reward = lambda text, r: dc.reward(text, r)
    else:
        levels = None if dataset == "gsm8k" else C.LEVELS
        train, _ = data_math.make_split(dataset, C.TRAIN_SIZE, 200, C.DATA_SEED, levels=levels)
        mk_prompt = lambda r: data_math.build_prompt(tok, r["question"])
        row_reward = lambda text, r: math_reward(text, r["gt"])["reward"]
    drng = random.Random(C.DATA_SEED)
    step_batches = [[drng.randrange(len(train)) for _ in range(B)] for _ in range(num_steps)]

    llm = LLM(model=C.MODEL, dtype=C.DTYPE, gpu_memory_utilization=a.gpu_mem_util,
              max_model_len=4096, enforce_eager=False, disable_log_stats=True,
              enable_prefix_caching=False,
              tensor_parallel_size=a.tensor_parallel_size,
              worker_extension_cls="es_bench.axis_probe.src.axis_worker.AxisWorker")
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=42, stop=C.STOP)
    llm.collective_rpc("es_snapshot_base")
    if which == "base":
        llm.collective_rpc("es_snapshot_theta0")
    elif momentum or tilt_variant:
        llm.collective_rpc("es_mom_init")
    counts = llm.collective_rpc("es_param_count")
    d = sum(counts) if three_point or regression or cosine_tilt else counts[0]
    if regression:
        if not 0 < sigma < math.inf or B <= 0:
            raise ValueError("regression_tilt needs positive finite sigma and batch size")
        h_ref = a.regression_h_ref or 1 / (B * (sigma * a.regression_lambda_max)**2)
        next_lambda = a.regression_lambda_min
        alignment_ema = curvature_ema = None
    if three_point:
        if not math.isfinite(sigma) or sigma <= 0 or B <= 0:
            raise ValueError("three_point_tilt needs positive sigma and batch size")
        probe_delta = a.three_point_delta or sigma * math.sqrt(d)
        curvature_ref = a.three_point_h_ref or 1 / (B * probe_delta**2)
        # One changed binary outcome across the two end points sets a scale floor.
        slope_floor = 1 / (2 * B * probe_delta)
        grad_scale = slope_floor
    sigma_scale = sigma * math.sqrt(d)            # Gaussian perturbation norm ~ sigma*sqrt(d)

    Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    if swanlab is not None:
        import eval_core
        print("[eval] evaluating base model before training...", flush=True)
        base_eval = eval_core.eval_on_llm(
            llm, tok, cap=a.eval_cap, max_tokens=max_tokens,
            perq_prefix=a.out_prefix + "_baseeval",
            include_countdown=(dataset == "countdown")
        )
        swanlab.log(eval_swanlab_metrics(base_eval, "eval_base"), step=0)

    kl_rec = None
    if a.kl:
        import kl as klmod
        kl_prompts = klmod.build_kl_prompts(tok, C.KL_N_PROMPTS, C.DATA_SEED, C.LEVELS, C.TRAIN_SIZE)
        kl_rec = klmod.capture_base(llm, kl_prompts, max_tokens=C.MAX_TOKENS)
        print(f"[kl] base-vs-base drift={klmod.drift(llm, tok, kl_rec):.2e}", flush=True)

    # ---- adaptive-sigma controller state ----
    # Signal: fitness_std, which IS the ES gradient norm up to a known constant. With
    # eps_i near-orthogonal in d dimensions,
    #     ||g_hat|| = ||(1/(N*sigma)) sum_i (f_i - f_bar) eps_i|| ~ sqrt(d/N) * std(f) / sigma
    # so std(f) and ||g_hat|| differ only by sqrt(d/N)/sigma. Unlike the probe's
    # sum_k a_k (z+ - z-), std(f) is defined for the vanilla arm too, and unlike ||Delta||
    # (which z-scoring pins to the constant alpha*sqrt(d/N)) it actually varies:
    # measured coefficient of variation 0.59-0.64 across the 2026-08-10 arms.
    #
    # The controller is CAUSAL: sigma for step t is chosen from fitness_std observed at
    # steps < t, because members must be perturbed before their fitness exists.
    fs_ema = None
    fs_ref = None
    fs_warm = []
    sigma0 = sigma

    llm.collective_rpc("es_reset_peak_mem")   # measure the TRAINING loop, not model load
    prng = random.Random(a.pop_seed)
    jf = open(a.out_prefix + ".jsonl", "w")
    cum_disp = 0.0
    cum_disp_frac = 0.0
    t_run0 = time.perf_counter()
    # Adaptive-κ state: corr(z, ζ) from the most recent step whose members were actually tilted.
    # Causal like sigma_adapt -- κ_t is fixed before step t's members are drawn.
    adapt_signal = None
    momentum_cosine = None
    axis_estimate = None

    # Intermediate eval tracking. eval_history is also flushed to its own JSONL after every
    # intermediate eval, not just into the summary at the end: a 100-step arm is ~1.4 h and any
    # kill (OOM, preemption, Ctrl-C) would otherwise discard every curve point already paid for.
    eval_history = []  # will hold {step: int, eval_result: dict, eval_seconds: float}
    ef = open(a.out_prefix + "_evalcurve.jsonl", "w") if a.eval_interval else None

    def member_primary(prompts, rows):
        """Returns (mean reward, tokens, per-question correctness as a bitmask).

        The bitmask (bit b = member solved problem b of this step's CRN batch) is what
        makes split-half Spearman computable post hoc: split the B problems into halves,
        score each member on each half, correlate the two rankings. The 2026-08-09 run
        logged only the mean and therefore could not answer whether MATH L3-5 carries any
        extractable member-ranking signal at all -- the question that would explain its
        null results. correct_bits is one Python int per member (fine for B<=1024).
        """
        rewards, toks = [], 0
        chunk = max(1, mini_batch)
        for start in range(0, len(prompts), chunk):
            p_chunk = prompts[start:start + chunk]
            r_chunk = rows[start:start + chunk]
            outs = llm.generate(p_chunk, sp, use_tqdm=False)
            rewards.extend(row_reward(o.outputs[0].text, r) for o, r in zip(outs, r_chunk))
            toks += int(sum(len(o.outputs[0].token_ids) for o in outs))
        bits = 0
        for b, r in enumerate(rewards):
            if r >= 1.0:
                bits |= (1 << b)
        return float(np.mean(rewards)), toks, bits

    for step in range(num_steps):
        # ---- adaptive sigma: bigger ES gradient norm -> bigger perturbation ----
        sigma = sigma0
        sigma_ratio = 1.0
        if a.sigma_adapt and fs_ref is not None and fs_ref > 0 and fs_ema is not None:
            raw = (fs_ema / fs_ref) ** a.sigma_adapt_gain
            lo, hi = 1.0 / a.sigma_adapt_clip, a.sigma_adapt_clip
            sigma_ratio = min(hi, max(lo, raw))
            sigma = sigma0 * sigma_ratio
        sigma_scale = sigma * math.sqrt(d)

        batch = [train[i] for i in step_batches[step]]
        prompts = [mk_prompt(b) for b in batch]
        triplet = None

        # ---- tilt variant: kappa -> lambda, gated on ||m|| ----
        # Schedules (optional): cosine decay on λ, or piecewise half-tilt / half-vanilla.
        if tilt_variant:
            norms = llm.collective_rpc("es_axis_norm", args=("mom",))
            mom_norm = math.hypot(*norms) if three_point or regression or cosine_tilt else norms[0]
            if cosine_tilt:
                cosine_in = momentum_cosine
                kappa = momentum_cosine_kappa(cosine_in, a.tilt_kappa, a.tilt_kappa_min,
                                             a.momentum_cosine_lo, a.momentum_cosine_hi)
                lam_sched = kappa_to_lambda(kappa, d)
            elif regression:
                lam_sched = next_lambda
                kappa = lambda_to_kappa(lam_sched, d)
            elif three_point:
                if step >= a.tilt_warmup and mom_norm > 0.0:
                    triplet = measure_three_point_tilt(
                        llm, lambda: member_primary(prompts, batch), mom_norm, probe_delta,
                        grad_scale, curvature_ref, a.three_point_lambda_max)
                lam_sched = triplet.lam if triplet else 0.0
                kappa = lambda_to_kappa(lam_sched, d)
            elif axis_schedule:
                lam_sched = axis_schedule_lambda(axis_estimate, N, sigma, alpha, a.tilt_axis_schedule,
                                                 step - a.tilt_warmup)
                kappa = lambda_to_kappa(lam_sched, d)
            elif a.tilt_lambda_cosine:
                lam_sched = tilt_cosine_lambda(
                    step, num_steps,
                    kappa_to_lambda(a.tilt_kappa, d),
                    kappa_to_lambda(a.tilt_kappa_end, d),
                )
                kappa = lambda_to_kappa(lam_sched, d)
            elif a.tilt_half_vanilla:
                kappa = tilt_half_vanilla_kappa(
                    step, num_steps, a.tilt_kappa, a.tilt_switch_frac)
                lam_sched = kappa_to_lambda(kappa, d)
            elif a.tilt_adaptive:
                kappa = tilt_adaptive_kappa(adapt_signal, a.tilt_kappa, a.tilt_kappa_min,
                                            a.tilt_adapt_lo, a.tilt_adapt_hi,
                                            invert=a.tilt_adapt_invert)
                lam_sched = kappa_to_lambda(kappa, d)
            else:
                kappa = a.tilt_kappa
                lam_sched = kappa_to_lambda(kappa, d)
            # The worker folds 1/||m|| into its scalar coefficients, so the gate only needs
            # the norm -- a materialized m_hat would be a third full fp32 copy of the model,
            # which this card has no room for. ||m||=0 (nothing committed yet) disables tilt.
            use_tilt = (step >= a.tilt_warmup) and (kappa > 0.0) and (mom_norm > 0.0)
            lam = lam_sched if use_tilt else 0.0
        else:
            use_tilt = False
            lam = 0.0
            kappa = 0.0
            mom_norm = 0.0

        # ---- axis state and activation gate ----
        axis_norm0 = llm.collective_rpc("es_axis_norm", args=(which,))[0] if which else 0.0
        if which == "base":
            use_probe = axis_norm0 > a.anchor_threshold
            scale = 1.0
        else:
            use_probe, scale = False, 0.0

        # ---- population composition: 2 antithetic pairs, then Gaussians ----
        anchors = []   # (a_k, sign) in fixed order: +a1,-a1,+a2,-a2
        if use_probe:
            a1 = prng.uniform(0, a.a_max); a2 = prng.uniform(0, a.a_max)
            anchors = [(a1, +1), (a1, -1), (a2, +1), (a2, -1)]
        n_gauss = N - len(anchors)
        gauss_seeds = [prng.randrange(2**31 - 1) for _ in range(n_gauss)]

        fitness, member_bits, step_tokens = [], [], triplet.tokens if triplet else 0

        # Tilt variant: all N members are tilted Gaussians, no probe.
        # Reuse the gauss_seeds drawn above (same RNG stream as vanilla when use_probe=False /
        # lam=0) -- do NOT draw a second batch of seeds and discard the first.
        if tilt_variant:
            for seed in gauss_seeds:
                llm.collective_rpc("es_set_tilt_member", args=(seed, sigma, lam, mom_norm))
                f_, tk, bits = member_primary(prompts, batch)
                fitness.append(f_); member_bits.append(bits); step_tokens += tk
        else:
            # Probe variants: anchors first, then Gaussians
            for (av, sgn) in anchors:
                llm.collective_rpc("es_set_axis_member", args=(sgn * av * scale, which))
                f_, tk, bits = member_primary(prompts, batch)
                fitness.append(f_); member_bits.append(bits); step_tokens += tk
            for seed in gauss_seeds:
                llm.collective_rpc("es_set_member", args=(seed, sigma))
                f_, tk, bits = member_primary(prompts, batch)
                fitness.append(f_); member_bits.append(bits); step_tokens += tk

        f = np.array(fitness, dtype=np.float64)
        z = (f - f.mean()) / (f.std() + 1e-8)

        # Tilt variant: all z values are from tilted Gaussians
        if tilt_variant:
            gauss_z = z
            # Same convention as the vanilla path: the worker rebuilds the sigma-FREE direction
            # (xi + lam*zeta*m/||m||), so c carries alpha/N and the estimator's 1/sigma stays
            # implicit. Tilt changes the DIRECTION members are drawn along, never the step scale.
            gauss_coeffs = ((alpha / N) * gauss_z).tolist()
            s_axis = 0.0
            pair_fdiff = []
            n_eff = float((z.sum() ** 2) / (z ** 2).sum()) if (z ** 2).sum() > 0 else 0.0
        else:
            gauss_z = z[len(anchors):]
            gauss_coeffs = ((alpha / N) * gauss_z).tolist()
            s_axis = 0.0; pair_fdiff = []
            if use_probe:
                for (pi, av) in [((0, 1), anchors[0][0]), ((2, 3), anchors[2][0])]:
                    p_plus, p_minus = pi
                    s_axis += av * (z[p_plus] - z[p_minus])
                    pair_fdiff.append(float(f[p_plus] - f[p_minus]))
                s_axis *= (alpha / N) / sigma * scale
            n_eff = 0.0

        # Adaptive κ: read the momentum direction's usefulness off this step's members. Only a
        # step whose members were tilted carries it -- at λ=0 ζ_i never touched the weights, so
        # the old signal is kept rather than overwritten with noise.
        if tilt_variant and a.tilt_adaptive:
            signal_in = adapt_signal
            zetas = [tilt_zeta(s) for s in gauss_seeds]
            step_signal = tilt_momentum_signal(z, zetas) if use_tilt else None
            if step_signal is not None:
                adapt_signal = step_signal

        if axis_schedule:
            axis_estimate = (axis_schedule_estimate(f, (tilt_zeta(seed) for seed in gauss_seeds), lam, sigma)
                             if use_tilt else None)

        # Build tilt_params dict if tilt is active
        tilt_params = None
        if tilt_variant and use_tilt:
            tilt_params = {"lam": lam, "mom_norm": mom_norm}

        mom_beta_arg = None
        if tilt_variant:
            mom_beta_arg = a.tilt_mom_beta
        elif momentum:
            mom_beta_arg = a.mom_beta

        apply_momentum = ((momentum and step >= a.mom_warmup)
                          or (a.scaled_momentum_update and step >= a.tilt_warmup))
        results = llm.collective_rpc(
            "es_commit_update_axis",
            args=(gauss_seeds, gauss_coeffs, s_axis, which, mom_beta_arg, tilt_params,
                  cosine_tilt, apply_momentum))
        res = results[0]
        momentum_scale = None
        if apply_momentum:
            delta_norm = math.sqrt(sum(r["delta_sq"] for r in results))
            momentum_norm = math.sqrt(sum(r["momentum_sq"] for r in results))
            if momentum and momentum_norm == 0.0 and delta_norm > 0.0:
                # Exact cancellation leaves no momentum direction. Commit the vanilla step.
                llm.collective_rpc("es_commit_update_axis", args=(gauss_seeds, gauss_coeffs, 0.0, None))
            else:
                momentum_scale = delta_norm / momentum_norm if momentum_norm > 0.0 else 0.0
                llm.collective_rpc("es_apply_scaled_momentum", args=(momentum_scale,))
                if momentum_norm == 0.0:
                    delta_norm = 0.0
            res = dict(res, delta_sq=delta_norm**2)
        elif momentum or cosine_tilt:
            res["delta_sq"] = sum(r["delta_sq"] for r in results)
        if cosine_tilt:
            momentum_cosine = momentum_cosine_signal(results)

        update_l2 = math.sqrt(max(res["delta_sq"], 0.0))
        signed_disp = res["signed_disp"]
        disp_frac = (signed_disp / res["axis_norm"]) if res["axis_norm"] > 0 else 0.0
        cum_disp += signed_disp
        cum_disp_frac += disp_frac
        probe_pert_norm = (np.mean([av for av, _ in anchors]) * scale * axis_norm0) if anchors else 0.0
        scale_ratio = (sigma_scale / probe_pert_norm) if probe_pert_norm > 0 else float("inf")

        row = {
            "step": step, "warmup": step < warmup, "variant": a.variant, "axis": which,
            "population_size": N, "use_probe": use_probe,
            "axis_norm": axis_norm0, "axis_scale": scale,
            "signed_disp": signed_disp, "cum_disp": cum_disp,
            "signed_disp_frac": disp_frac, "cum_disp_frac": cum_disp_frac,
            "anchor_radii": [av for av, sg in anchors if sg > 0],
            "pair_fdiff": pair_fdiff, "s_axis": s_axis,
            "sigma": sigma, "sigma_ratio": sigma_ratio,
            "fs_ema": fs_ema, "fs_ref": fs_ref,
            # alpha is untouched by the controller, but the update is Delta = alpha*sigma*g_hat,
            # so the EFFECTIVE learning rate moves with sigma. Logged to keep that visible.
            "effective_lr": alpha * sigma,
            "sigma_scale": sigma_scale, "probe_pert_norm": probe_pert_norm,
            "scale_ratio": scale_ratio, "scale_flag": bool(scale_ratio > 10 or scale_ratio < 0.1),
            "fitness": [float(x) for x in f], "z": [float(x) for x in z],
            "correct_bits": member_bits, "batch_size": B,
            "gauss_seeds": gauss_seeds,
            "fitness_std": float(f.std()),
            "zero_update": update_l2 == 0.0 if momentum or a.scaled_momentum_update else bool(f.std() < 1e-12),
            "update_l2": update_l2, "tokens": step_tokens,
        }
        if momentum or a.scaled_momentum_update:
            row["momentum_update"] = apply_momentum
            row["momentum_norm_matched"] = True
            row["momentum_scale"] = momentum_scale
        # Tilt-specific logging
        if cosine_tilt:
            row.update(momentum_cosine_in=cosine_in, momentum_cosine=momentum_cosine)
        if regression:
            fit = (fit_regression_tilt(f, (tilt_zeta(seed) for seed in gauss_seeds), sigma, lam)
                   if use_tilt else None)
            if fit is None:
                next_lambda = a.regression_lambda_min
                alignment_ema = curvature_ema = None
            else:
                decay = a.regression_decay
                if alignment_ema is None:
                    alignment_ema, curvature_ema = fit.alignment, abs(fit.curvature)
                else:
                    alignment_ema = decay * alignment_ema + (1 - decay) * fit.alignment
                    curvature_ema = decay * curvature_ema + (1 - decay) * abs(fit.curvature)
                next_lambda = regression_tilt_lambda(alignment_ema, curvature_ema, h_ref,
                                                     a.regression_lambda_min, a.regression_lambda_max)
            row.update(regression_fit=fit._asdict() if fit else None, regression_alignment_ema=alignment_ema,
                       regression_curvature_ema=curvature_ema, regression_next_lambda=next_lambda)
        if three_point:
            row.update({
                "three_point_queries": 3 if triplet else 0,
                "three_point_tokens": triplet.tokens if triplet else 0,
                "three_point_delta": probe_delta,
                "three_point_grad_scale": grad_scale,
                "three_point_probe": triplet._asdict() if triplet else None,
            })
            # Linear response predicts Var(reward)/σ² ≈ ||g||² + λ² (p·g)².
            # Shared-prompt noise and nonlinearities make this a scale proxy.
            slope_sq = triplet.slope**2 if triplet else 0.0
            base_energy = float(f.var(ddof=1)) / sigma**2 - lam**2 * slope_sq
            grad_scale = math.sqrt(max(slope_floor**2, slope_sq, base_energy))
        if tilt_variant:
            row["tilt_kappa"] = kappa
            row["tilt_kappa0"] = a.tilt_kappa
            row["tilt_kappa_end"] = a.tilt_kappa_end
            row["tilt_lambda"] = lam
            row["tilt_lambda_sched"] = lam_sched
            row["tilt_lambda_cosine"] = bool(a.tilt_lambda_cosine)
            row["tilt_half_vanilla"] = bool(a.tilt_half_vanilla)
            row["tilt_switch_frac"] = a.tilt_switch_frac if a.tilt_half_vanilla else None
            row["tilt_active"] = use_tilt
            row["mom_norm"] = mom_norm
            row["n_eff"] = n_eff
            if a.tilt_adaptive:
                row["tilt_adapt_signal_in"] = signal_in      # what set this step's κ
                row["tilt_adapt_signal"] = step_signal      # measured on this step's members
                row["tilt_zetas"] = zetas
        # ---- advance the controller AFTER this step's fitness exists (causality) ----
        if a.sigma_adapt:
            fs = float(f.std())
            fs_ema = fs if fs_ema is None else a.sigma_adapt_ema * fs_ema + (1 - a.sigma_adapt_ema) * fs
            if step < a.sigma_adapt_warmup:
                fs_warm.append(fs)
            elif fs_ref is None:
                fs_ref = float(np.mean(fs_warm)) if fs_warm else None

        jf.write(json.dumps(row) + "\n"); jf.flush()
        if step % 5 == 0 or step < warmup:
            fd = ",".join(f"{x:+.3f}" for x in pair_fdiff) if pair_fdiff else "-"
            print(f"[{a.variant} N={N} s{a.pop_seed}] step {step} axis={axis_norm0:.3g} "
                  f"disp={signed_disp:+.3f} frac={disp_frac:+.4f} cum={cum_disp:+.2f} "
                  f"f+-f-=[{fd}] probe={use_probe} |D|={update_l2:.2e}", flush=True)

        # ---- intermediate evaluation every N updates ----
        # Runs AFTER commit, so we evaluate the committed θ_t, not a perturbed member.
        # axis_worker.es_commit_update_axis already updated _es_base and copied to model params,
        # so llm.generate() will use the correct weights.
        #
        # Gated on step+1, not step (changed 2026-08-28). step is 0-based and step 0 commits a
        # real update, so the commit above is update number step+1. The old `step % interval`
        # form therefore evaluated updates 11/21/.../91 while labelling them 10/20/.../90, and
        # never reached num_steps at all -- the 3B countdown run's last point is 91 of 100
        # updates with no measurement of the end state (COUNTDOWN_3B_SINGLE_GPU.md). Gating on
        # step+1 puts the curve on exactly interval/2*interval/.../num_steps updates, which
        # requires interval to divide num_steps. The old `step > 0` guard is gone: it is
        # redundant here and at interval=1 it wrongly dropped the first update.
        if a.eval_interval and (step + 1) % a.eval_interval == 0:
            import eval_core
            n_upd = step + 1
            print(f"[eval] intermediate eval after {n_upd} updates...", flush=True)
            t_eval = time.perf_counter()
            eval_result = eval_core.eval_on_llm(
                llm, tok, cap=a.eval_cap, max_tokens=max_tokens,
                perq_prefix=f"{a.out_prefix}_eval_upd{n_upd:03d}",
                include_countdown=(dataset == "countdown")
            )
            eval_sec = time.perf_counter() - t_eval
            # Both keys: `updates` is the meaningful axis, `step` keeps rows joinable to the
            # per-step jsonl. Curves written before this change carry `step` only, and their
            # step k is k+1 updates -- do not overlay the two without relabelling.
            rec = {"updates": n_upd, "step": step, "eval_result": eval_result, "eval_seconds": eval_sec}
            eval_history.append(rec)
            if ef is not None:
                ef.write(json.dumps(rec) + "\n"); ef.flush()
            if swanlab is not None:
                swanlab.log(eval_swanlab_metrics(eval_result, "eval"), step=n_upd)
            # Print a one-line summary
            cd_acc = eval_result.get("countdown", {}).get("accuracy") if isinstance(eval_result.get("countdown"), dict) else None
            print(f"[eval] {n_upd} updates done in {eval_sec:.1f}s — countdown acc={cd_acc:.4f}" if cd_acc else
                  f"[eval] {n_upd} updates done in {eval_sec:.1f}s", flush=True)

        if swanlab is not None:
            swanlab_metrics = {
                "train/reward_mean": float(f.mean()),
                "train/reward_std": float(f.std()),
                "train/update_l2": update_l2,
            }
            if tilt_variant:
                swanlab_metrics.update({"tilt/kappa": kappa, "tilt/lambda": lam,
                                        "tilt/axis_ratio": math.hypot(1.0, lam)})
            if cosine_tilt:
                swanlab_metrics.update({"momentum/cosine_for_lambda": cosine_in,
                                        "momentum/cosine_after_update": momentum_cosine})
            swanlab.log({key: value for key, value in swanlab_metrics.items()
                         if value is not None}, step=step + 1)

    jf.close()
    if ef is not None:
        ef.close()

    kl_drift = None
    if a.kl and kl_rec is not None:
        import kl as klmod
        kl_drift = klmod.drift(llm, tok, kl_rec)
        print(f"[kl] final drift D={kl_drift:.4f}", flush=True)

    _peak = llm.collective_rpc("es_max_mem")[0]
    rows = [json.loads(l) for l in open(a.out_prefix + ".jsonl")]
    timed = [r for r in rows if not r["warmup"]]
    n_tie = sum(1 for r in timed for x in r["pair_fdiff"] if x == 0.0)
    n_pair = sum(len(r["pair_fdiff"]) for r in timed)
    summary = {
        "variant": a.variant, "axis": which, "model": C.MODEL,
        "population_size": N, "pop_seed": a.pop_seed, "num_steps": num_steps,
        "continuous_reward": a.continuous_reward if dataset == "countdown" else None,
        "a_max": a.a_max, "anchor_threshold": a.anchor_threshold,
        "mom_beta": a.mom_beta if momentum else None,
        "mom_warmup": a.mom_warmup if momentum else None,
        "disp_sign_means": "+ toward theta0" if which == "base" else None,
        "final_axis_norm": rows[-1]["axis_norm"] if rows else 0.0,
        "final_cum_disp": cum_disp,
        "final_cum_disp_frac": cum_disp_frac,
        "mean_signed_disp": float(np.mean([r["signed_disp"] for r in timed])) if timed else 0.0,
        "mean_signed_disp_frac": float(np.mean([r["signed_disp_frac"] for r in timed])) if timed else 0.0,
        "mean_pair_fdiff": float(np.mean([x for r in timed for x in r["pair_fdiff"]])) if n_pair else None,
        "pair_tie_rate": (n_tie / n_pair) if n_pair else None,
        "n_pairs_evaluated": n_pair,
        "steps_probe_active": int(sum(r["use_probe"] for r in timed)),
        "steps_scale_flagged": int(sum(r["scale_flag"] for r in timed)),
        "zero_update_rate": float(np.mean([r["zero_update"] for r in timed])) if timed else 0.0,
        "sigma_adapt": a.sigma_adapt,
        "sigma_adapt_gain": a.sigma_adapt_gain if a.sigma_adapt else None,
        "sigma_adapt_clip": a.sigma_adapt_clip if a.sigma_adapt else None,
        "sigma0": sigma0,
        "sigma_final": sigma,
        "sigma_ratio_mean": float(np.mean([r["sigma_ratio"] for r in timed])) if timed else 1.0,
        "sigma_ratio_min": float(np.min([r["sigma_ratio"] for r in timed])) if timed else 1.0,
        "sigma_ratio_max": float(np.max([r["sigma_ratio"] for r in timed])) if timed else 1.0,
        "gpu_mem_util": a.gpu_mem_util,
        "peak_mem_alloc_gb": _peak["max_allocated_bytes"] / 1e9,
        "peak_mem_reserved_gb": _peak["max_reserved_bytes"] / 1e9,
        "kl_proxy_drift": kl_drift,
        "s_per_step_mean": (time.perf_counter() - t_run0) / num_steps,
        "wall_clock_s": time.perf_counter() - t_run0,
        "eval_interval": a.eval_interval,
        "eval_history": eval_history,  # list of {step, eval_result, eval_seconds}
    }
    if momentum:
        summary["momentum_update"] = True
        summary["momentum_norm_matched"] = True
    if tilt_variant:
        summary.update({
            "tilt_kappa": a.tilt_kappa,
            "tilt_kappa_end": a.tilt_kappa_end,
            "tilt_lambda_cosine": bool(a.tilt_lambda_cosine),
            "tilt_half_vanilla": bool(a.tilt_half_vanilla),
            "tilt_switch_frac": a.tilt_switch_frac if a.tilt_half_vanilla else None,
            "tilt_switch_step": (int(num_steps * a.tilt_switch_frac)
                                 if a.tilt_half_vanilla else None),
            "tilt_mom_beta": a.tilt_mom_beta,
            "tilt_warmup": a.tilt_warmup,
            "tilt_lambda0": kappa_to_lambda(a.tilt_kappa, d),
            "tilt_lambda_end": kappa_to_lambda(a.tilt_kappa_end, d),
            "tilt_adaptive": bool(a.tilt_adaptive),
        })
        if three_point:
            summary.update({
                "three_point_delta": probe_delta, "three_point_h_ref": curvature_ref,
                "three_point_lambda_max": a.three_point_lambda_max,
                "three_point_queries": sum(r["three_point_queries"] for r in rows),
                "three_point_tokens": sum(r["three_point_tokens"] for r in rows),
                "tilt_lambda0": rows[0]["tilt_lambda"], "tilt_lambda_end": rows[-1]["tilt_lambda"],
            })
        if regression:
            summary.update(regression_lambda_min=a.regression_lambda_min,
                           regression_lambda_max=a.regression_lambda_max, regression_h_ref=h_ref,
                           regression_decay=a.regression_decay, tilt_lambda0=rows[0]["tilt_lambda"],
                           tilt_lambda_end=rows[-1]["tilt_lambda"])
        if cosine_tilt:
            summary.update(momentum_cosine_lo=a.momentum_cosine_lo,
                           momentum_cosine_hi=a.momentum_cosine_hi,
                           scaled_momentum_update=a.scaled_momentum_update,
                           tilt_kappa_min=a.tilt_kappa_min, tilt_kappa_max=a.tilt_kappa,
                           tilt_lambda0=rows[0]["tilt_lambda"],
                           tilt_lambda_end=rows[-1]["tilt_lambda"])
        if axis_schedule:
            summary["tilt_axis_schedule_max_lambda"] = a.tilt_axis_schedule
            summary["tilt_lambda0"] = rows[0]["tilt_lambda"]
            summary["tilt_lambda_end"] = rows[-1]["tilt_lambda"]
        if a.tilt_adaptive:
            ks = [r["tilt_kappa"] for r in rows if r.get("tilt_active")]
            sig = [r["tilt_adapt_signal"] for r in rows if r.get("tilt_adapt_signal") is not None]
            summary.update({
                "tilt_adapt_invert": bool(a.tilt_adapt_invert),
                "tilt_kappa_max": a.tilt_kappa, "tilt_kappa_min": a.tilt_kappa_min,
                "tilt_adapt_lo": a.tilt_adapt_lo, "tilt_adapt_hi": a.tilt_adapt_hi,
                "tilt_kappa_mean": float(np.mean(ks)) if ks else None,
                "tilt_kappa_at_min_frac": (float(np.mean([k <= a.tilt_kappa_min + 1e-12 for k in ks]))
                                           if ks else None),
                "tilt_kappa_at_max_frac": (float(np.mean([k >= a.tilt_kappa - 1e-12 for k in ks]))
                                           if ks else None),
                "tilt_adapt_signal_mean": float(np.mean(sig)) if sig else None,
                "tilt_adapt_signal_std": float(np.std(sig)) if sig else None,
            })
    if a.eval_final:
        import eval_core
        t0 = time.perf_counter()
        # A countdown-trained arm is measured on countdown (ID) AND the math battery (OOD),
        # the same direction as the 2026-07-30 battery. Adding countdown to a math-trained arm
        # would also be informative but changes what every existing math summary contains,
        # so it stays opt-in via the trained task.
        summary["eval_final"] = eval_core.eval_on_llm(llm, tok, cap=a.eval_cap, max_tokens=max_tokens,
                                                      perq_prefix=a.out_prefix + "_finaleval",
                                                      include_countdown=(dataset == "countdown"))
        summary["eval_max_tokens"] = max_tokens
        summary["eval_seconds"] = time.perf_counter() - t0
        if swanlab is not None:
            swanlab.log(eval_swanlab_metrics(summary["eval_final"], "eval_final"), step=num_steps)
    if swanlab is not None:
        swanlab.finish()
    with open(a.out_prefix + "_summary.json", "w") as f2:
        json.dump(summary, f2, indent=2)
    print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "eval_final"}, indent=2), flush=True)
    if "eval_final" in summary:
        print("EVAL_FINAL:", json.dumps(summary["eval_final"], indent=2), flush=True)


if __name__ == "__main__":
    main()
