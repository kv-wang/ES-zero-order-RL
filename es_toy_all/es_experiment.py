"""Paired, derivative-free experiments for momentum-guided Gaussian ES.

Run: python es_experiment.py --out results
Only NumPy is needed for experiments; Matplotlib is needed by plot_results.py.
All optimization updates use function values, never the diagnostic gradients.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np


METHODS = {
    "isotropic": {"shape": "isotropic", "shrink": False, "correct": False},
    "sigma_only": {"shape": "isotropic", "shrink": True, "correct": False},
    "shape_only": {"shape": "adaptive", "shrink": False, "correct": False},
    "adaptive": {"shape": "adaptive", "shrink": True, "correct": False},
    "fixed_shape": {"shape": "fixed", "shrink": True, "correct": False},
    "corrected": {"shape": "adaptive", "shrink": True, "correct": True},
}
LABELS = {
    "isotropic": "Isotropic momentum ES",
    "sigma_only": "Adaptive sigma only",
    "shape_only": "Adaptive lambda only",
    "adaptive": "Adaptive lambda + sigma",
    "fixed_shape": "Fixed lambda + adaptive sigma",
    "corrected": "Adaptive + inverse covariance",
}


class Problem:
    def __init__(self, name: str, dimension=None, setup_seed=431, observation_noise=None,
                 data_batch_size=None, condition_number=100.0, initial_scale=1.0):
        self.name = name
        self.d = (10 if name == "rosenbrock" else 30) if dimension is None else int(dimension)
        self.initial_scale = float(initial_scale)
        self.lr_scale = 2000.0 if name == "rosenbrock" else 1.0
        self.noise = (0.01 if name == "noisy_sphere" else 0.0) if observation_noise is None else float(observation_noise)
        self.data_batch = (64 if data_batch_size is None else int(data_batch_size)) if name == "minibatch_regression" else None
        setup = np.random.default_rng(setup_seed)
        if name == "ellipsoid":
            self.rotation = np.linalg.qr(setup.normal(size=(self.d, self.d)))[0]
            self.eigenvalues = np.geomspace(1.0 / condition_number, 1.0, self.d)
        if name == "minibatch_regression":
            self.A = setup.normal(size=(2048, self.d)) * np.sqrt(
                np.geomspace(0.1, 1.0, self.d)
            )
            true_x = setup.normal(size=self.d)
            self.y = self.A @ true_x + 0.1 * setup.normal(size=2048)
            self.opt = np.linalg.lstsq(self.A, self.y, rcond=None)[0]
            self.H = self.A.T @ self.A / len(self.y)

    def initial(self, seeds):
        x = self.initial_scale * np.stack([np.random.default_rng(s + 100000).normal(size=self.d) for s in seeds])
        if self.name == "rosenbrock":
            center = np.resize(np.array([-1.2, 1.0]), self.d)
            return center + 0.1 * x
        if self.name == "minibatch_regression":
            return x + self.opt
        return x

    def gap(self, x):
        if self.name in ("sphere", "noisy_sphere"):
            return 0.5 * np.sum(x * x, axis=-1)
        if self.name == "ellipsoid":
            rotated = x @ self.rotation
            return 0.5 * np.sum(rotated * rotated * self.eigenvalues, axis=-1)
        if self.name == "rosenbrock":
            return np.sum(100 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (1 - x[..., :-1]) ** 2, axis=-1)
        if self.name == "quartic":
            return np.sum(0.5 * x**2 + 0.1 * x**3 + 0.25 * x**4, axis=-1)
        dx = x - self.opt
        return 0.5 * np.sum((dx @ self.H) * dx, axis=-1)

    def gradient_diagnostic_only(self, x):
        if self.name in ("sphere", "noisy_sphere"):
            return x
        if self.name == "ellipsoid":
            return ((x @ self.rotation) * self.eigenvalues) @ self.rotation.T
        if self.name == "quartic":
            return x + 0.3 * x**2 + x**3
        if self.name == "minibatch_regression":
            return (x - self.opt) @ self.H
        g = np.zeros_like(x)
        g[..., :-1] += -400 * x[..., :-1] * (x[..., 1:] - x[..., :-1] ** 2) + 2 * (x[..., :-1] - 1)
        g[..., 1:] += 200 * (x[..., 1:] - x[..., :-1] ** 2)
        return g

    def oracle(self, points, batch=None):
        # points: [learning rates, seeds, directions, dimensions].
        if self.data_batch is None:
            return self.gap(points)
        # Exactly the mini-batch squared loss, expressed as a quadratic to
        # avoid materializing [rates, seeds, directions, data, dimensions].
        hessian, linear, constant = batch
        hp = np.einsum("lski,sij->lskj", points, hessian, optimize=True)
        return (0.5 * np.sum(hp * points, axis=-1)
                - np.einsum("lski,si->lsk", points, linear)
                + constant[None, :, None])


def make_random_streams(problem, seeds):
    # Separate streams ensure extra noise / data do not change Gaussian draws.
    return [[np.random.default_rng(np.random.SeedSequence([s, stream]))
             for s in seeds] for stream in (31, 47, 59)]


def norm(x):
    return np.linalg.norm(x, axis=-1)


def lambda_from_cosine(cosine, config):
    """Variance-ratio policies; cosine is from two PAST momenta.

    ema_excess uses beta**lag as an approximate autocorrelation baseline
    for an EMA of temporally independent, stationary gradient noise. This
    is a heuristic for actual ES trajectories, not an exact debiasing rule.
    """
    rule = config.get("lambda_rule", "power")
    cap = config["lambda_max"]
    if rule == "threshold":
        threshold = config.get("cos_threshold", 0.8)
        reliability = np.clip((cosine - threshold) / (1 - threshold), 0, 1)**2
    elif rule == "ema_excess":
        lag = config.get("cosine_lag", config.get("update_interval", 1))
        threshold = config["beta"]**lag
        reliability = np.clip((cosine - threshold) / (1 - threshold), 0, 1)**2
    elif rule == "axis_squared":
        reliability = np.clip(cosine, -1, 1)**2
    elif rule == "power":
        reliability = np.maximum(cosine, 0)**config["cos_power"]
    else:
        raise ValueError(f"Unknown lambda rule: {rule}")
    return 1 + (cap - 1) * reliability


def inverse_covariance_vector(vector, axis, scale, lam):
    along = np.sum(vector * axis, axis=-1)
    return vector / scale[..., None] + ((1 / lam - 1) / scale * along)[..., None] * axis


def split_agreement(first, second, threshold=0.0):
    """Consistency heuristic in [0,1], not a formal confidence interval."""
    cross = 2 * np.sum(first * second, axis=-1)
    energy = np.sum(first**2 + second**2, axis=-1)
    agreement = np.where(energy > 1e-30, cross / np.maximum(energy, 1e-30), 0.0)
    agreement = np.nan_to_num(agreement, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip((agreement - threshold) / (1 - threshold), 0, 1)


def run(problem, method, seeds, lrs, config, diagnostics=False):
    """Vectorize seeds and learning rates; replay identical draws per method."""
    spec = METHODS[method]
    steps, pairs = config["steps"], config["pairs"]
    beta, warmup = config["beta"], config["warmup"]
    lam_max, sigma0 = config["lambda_max"], config["sigma0"]
    update_interval = int(config.get("update_interval", 1))
    cosine_lag = int(config.get("cosine_lag", update_interval))
    if update_interval < 1 or cosine_lag < 1:
        raise ValueError("update_interval and cosine_lag must be positive")
    sensitivity_mode = config.get("lambda_controller", "cosine") == "sensitivity"
    sensitivity_signal = config.get("sensitivity_signal", "block_gradient")
    use_split = config.get("confidence_mode", "none") == "split" or sensitivity_mode
    if use_split and pairs % 2:
        raise ValueError("Split evidence requires an even number of antithetic pairs")
    s, d = len(seeds), problem.d
    x = np.broadcast_to(problem.initial(seeds), (len(lrs), s, d)).copy()
    m = np.zeros_like(x)
    history = deque([m.copy()], maxlen=cosine_lag + 1)
    mhat = np.zeros_like(x)
    reference = np.zeros(x.shape[:-1])
    alive = np.ones(x.shape[:-1], dtype=bool)
    losses = np.empty((steps + 1, len(lrs), s))
    losses[0] = problem.gap(x)
    traces = {k: np.full((steps, len(lrs), s), np.nan)
              for k in ("lambda", "sigma", "cos_m", "cos_used", "alignment", "momentum_norm",
                        "distribution_update", "axis_current_cos", "split_confidence",
                        "parallel_gain", "estimator_scale", "sensitivity", "eta_sensitivity")} if diagnostics else {}
    if diagnostics and config.get("record_vectors", False):
        for key in ("momentum", "axis"):
            traces[key] = np.full((steps, len(lrs), s, d), np.nan)
    direction_rngs, data_rngs, noise_rngs = make_random_streams(problem, seeds)
    lr = np.asarray(lrs)[:, None, None]
    u = np.zeros_like(x)
    lam = np.ones(x.shape[:-1])
    sigma = np.full(x.shape[:-1], sigma0)
    cos_used = np.zeros(x.shape[:-1])
    split_first, split_second = np.zeros_like(x), np.zeros_like(x)
    confidence = np.ones(x.shape[:-1])
    block_x_sum = np.zeros_like(x)
    block_count = 0
    previous_first = previous_second = previous_block_x = None
    evidence_ema_first, evidence_ema_second, position_ema = np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    sensitivity = np.zeros(x.shape[:-1])
    sensitivity_valid = np.zeros(x.shape[:-1], dtype=bool)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for t in range(steps):
            m_norm = norm(m)
            current_u = m / np.maximum(m_norm[..., None], 1e-30)
            lagged_m = history[0] if len(history) > cosine_lag else np.zeros_like(m)
            denom = m_norm * norm(lagged_m)
            cosine = np.where(denom > 1e-24, np.sum(m * lagged_m, axis=-1) / np.maximum(denom, 1e-30), 0)
            cosine = np.clip(cosine, -1.0, 1.0)
            refresh = t >= warmup and (t - warmup) % update_interval == 0
            if t < warmup:
                # The covariance is I regardless of this diagnostic direction.
                u = current_u
                cos_used = cosine
            if refresh:
                u = current_u.copy()
                cos_used = cosine.copy()
                previous_lam = lam.copy()
                target_lam = np.ones_like(m_norm)
                if spec["shape"] == "adaptive":
                    target_lam = lambda_from_cosine(cosine, config)
                elif spec["shape"] == "fixed":
                    target_lam = np.full_like(m_norm, lam_max)
                if use_split:
                    evidence_first = evidence_ema_first if sensitivity_signal != "block_gradient" else split_first
                    evidence_second = evidence_ema_second if sensitivity_signal != "block_gradient" else split_second
                    confidence = split_agreement(evidence_first, evidence_second, config.get("confidence_threshold", 0.0))
                    if not sensitivity_mode:
                        target_lam = 1 + (target_lam - 1) * confidence**config.get("confidence_power", 2)
                if sensitivity_mode:
                    if sensitivity_signal == "block_gradient":
                        first_mean = split_first / max(block_count, 1)
                        second_mean = split_second / max(block_count, 1)
                        block_x = block_x_sum / max(block_count, 1)
                    else:
                        bias_factor = max(1 - beta**t, 1e-30)
                        first_mean, second_mean = evidence_ema_first / bias_factor, evidence_ema_second / bias_factor
                        # Matching EMA positions avoids comparing a lagging
                        # gradient average with an unsmoothed parameter point.
                        block_x = position_ema / bias_factor
                    sensitivity_valid.fill(False)
                    if previous_first is not None:
                        da, db = first_mean - previous_first, second_mean - previous_second
                        movement = norm(block_x - previous_block_x)
                        gradient_change = norm(0.5 * (da + db))
                        noise_margin = config.get("sensitivity_noise_margin", 1.0) * norm(0.5 * (da - db))
                        raw_sensitivity = (gradient_change + noise_margin) / np.maximum(movement, 1e-20)
                        sensitivity_valid = (movement > 1e-14) & np.isfinite(raw_sensitivity)
                        # React immediately to increasing sensitivity; let the
                        # estimate decay gradually when the landscape calms.
                        sensitivity = np.where(sensitivity_valid, np.maximum(raw_sensitivity,
                            config.get("sensitivity_decay", 0.5) * sensitivity), sensitivity)
                    previous_first, previous_second, previous_block_x = first_mean.copy(), second_mean.copy(), block_x.copy()
                    max_gain = d * lam_max / (d - 1 + lam_max)
                    eta_L = np.asarray(lrs)[:, None] * sensitivity
                    allowed_gain = np.clip(config.get("sensitivity_budget", 1.0) / np.maximum(eta_L, 1e-20), 1, max_gain)
                    evidence = confidence**config.get("confidence_power", 2)
                    if config.get("sensitivity_cosine_gate", False):
                        evidence *= np.maximum(cosine, 0)**2
                    target_gain = np.where(sensitivity_valid, 1 + evidence * (allowed_gain - 1), 1.0)
                    target_lam = target_gain * (d - 1) / (d - target_gain)
                split_first.fill(0)
                split_second.fill(0)
                block_x_sum.fill(0)
                block_count = 0
                if config.get("parallel_gain_cap") is not None:
                    bound = min(float(config["parallel_gain_cap"]), d - 1e-6)
                    target_lam = np.minimum(target_lam, bound * (d-1) / (d-bound))
                rise = float(config.get("lambda_rise_rate", 1.0))
                lam = np.where(target_lam > previous_lam,
                               np.exp((1-rise)*np.log(previous_lam) + rise*np.log(target_lam)), target_lam) if rise < 1 else target_lam
                lam = np.where(m_norm > 1e-30, lam, 1.0)
                sigma = np.full_like(m_norm, sigma0)
                if spec["shrink"]:
                    ratio = norm(mhat) / np.maximum(reference / warmup, 1e-30)
                    variance_factor = np.clip(ratio, config["sigma_floor_ratio"]**2, 1)
                    sigma *= np.sqrt(variance_factor)
            # Trace normalization makes E||sigma * epsilon||^2 = d*sigma^2.
            a = d / (d - 1 + lam)
            z = np.stack([rng.normal(size=(pairs, d)) for rng in direction_rngs])
            proj = np.sum(z[None, ...] * u[:, :, None, :], axis=-1)
            eps = np.sqrt(a)[..., None, None] * (
                z[None, ...] + (np.sqrt(lam) - 1)[..., None, None] * proj[..., None] * u[:, :, None, :]
            )
            delta = sigma[..., None, None] * eps
            batch = None
            if problem.data_batch is not None:
                indices = np.stack([rng.integers(0, len(problem.y), size=problem.data_batch) for rng in data_rngs])
                ab, yb = problem.A[indices], problem.y[indices]
                batch = (np.einsum("sbi,sbj->sij", ab, ab) / problem.data_batch,
                         np.einsum("sbi,sb->si", ab, yb) / problem.data_batch,
                         0.5 * np.mean(yb**2, axis=-1))
            plus = problem.oracle(x[:, :, None, :] + delta, batch)
            minus = problem.oracle(x[:, :, None, :] - delta, batch)
            if problem.noise:
                noise = np.stack([rng.normal(size=(2, pairs)) for rng in noise_rngs])
                plus += problem.noise * noise[None, :, 0, :]
                minus += problem.noise * noise[None, :, 1, :]
            contributions = ((plus - minus) / (2 * sigma[..., None]))[..., None] * eps
            g = np.mean(contributions, axis=-2)
            if use_split:
                first = np.mean(contributions[..., :pairs//2, :], axis=-2)
                second = np.mean(contributions[..., pairs//2:, :], axis=-2)
                # Correct the CURRENT sampling covariance for the reliability
                # diagnostic only. Otherwise an elongated sampler can amplify
                # its own apparent directional evidence.
                corrected_first = np.where(alive[..., None], inverse_covariance_vector(first, u, a, lam), 0)
                corrected_second = np.where(alive[..., None], inverse_covariance_vector(second, u, a, lam), 0)
                split_first += corrected_first
                split_second += corrected_second
                signal_first = first if sensitivity_signal == "raw_momentum" else corrected_first
                signal_second = second if sensitivity_signal == "raw_momentum" else corrected_second
                evidence_ema_first = beta * evidence_ema_first + (1-beta)*np.where(alive[..., None], signal_first, 0)
                evidence_ema_second = beta * evidence_ema_second + (1-beta)*np.where(alive[..., None], signal_second, 0)
                position_ema = beta * position_ema + (1-beta)*np.where(alive[..., None], x, 0)
                block_x_sum += np.where(alive[..., None], x, 0)
                block_count += 1
            if spec["correct"]:
                along = np.sum(g * u, axis=-1)
                g = g / a[..., None] + ((1 / lam - 1) / a * along)[..., None] * u
            estimator_scale = 1 / (a * lam) if config.get("normalize_estimator_gain", False) else np.ones_like(lam)
            g = g * estimator_scale[..., None]
            if diagnostics:
                exact_g = problem.gradient_diagnostic_only(x)
                alignment = np.sum(u * exact_g, axis=-1) / np.maximum(norm(exact_g), 1e-30)
                for key, value in (("lambda", lam), ("sigma", sigma), ("cos_m", cosine),
                                   ("cos_used", cos_used), ("distribution_update", np.full_like(lam, refresh)),
                                   ("split_confidence", confidence), ("parallel_gain", a*lam),
                                   ("estimator_scale", estimator_scale),
                                   ("sensitivity", np.where(sensitivity_valid, sensitivity, np.nan)),
                                   ("eta_sensitivity", np.where(sensitivity_valid, np.asarray(lrs)[:, None]*sensitivity, np.nan)),
                                   ("axis_current_cos", np.sum(u * current_u, axis=-1)),
                                   ("alignment", alignment), ("momentum_norm", norm(mhat))):
                    traces[key][t] = np.where(alive, value, np.nan)
                if config.get("record_vectors", False):
                    traces["momentum"][t] = np.where(alive[..., None], m, np.nan)
                    traces["axis"][t] = np.where(alive[..., None], u, np.nan)
            m = beta * m + (1 - beta) * g
            mhat = m / (1 - beta**(t + 1))
            if t < warmup:
                reference += norm(mhat)
            x = x - lr * mhat
            value = problem.gap(x)
            alive &= np.isfinite(value) & (value < 1e15) & np.all(np.isfinite(x), axis=-1)
            losses[t + 1] = np.where(alive, value, np.inf)
            # Failed trials remain failed; zero placeholders prevent NaNs
            # from slowing unrelated trials. No reset is used to rescue them.
            x = np.where(alive[..., None], x, 0.0)
            m = np.where(alive[..., None], m, 0.0)
            mhat = np.where(alive[..., None], mhat, 0.0)
            history.append(m.copy())
    return losses, traces


def choose_lr(losses):
    relative = losses / losses[0:1]
    clipped = np.log10(np.clip(relative, 1e-16, 1e16))
    final = np.median(clipped[-1], axis=-1)
    auc = np.median(np.mean(clipped[1:], axis=0), axis=-1)
    # Final error is primary; within 0.05 log10 units prefer faster convergence.
    eligible = np.flatnonzero(final <= np.min(final) + 0.05)
    idx = eligible[np.argmin(auc[eligible])]
    return int(idx), final, auc


def paired_bootstrap_ratio(a, b):
    # Geometric mean paired ratio, capped only at a numerical accuracy floor.
    # Never drop failed seeds to manufacture a finite aggregate.
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return [float("nan")] * 3
    delta = np.log10(np.maximum(a, 1e-16)) - np.log10(np.maximum(b, 1e-16))
    rng = np.random.default_rng(678)
    bootstrap = np.mean(delta[rng.integers(len(a), size=(10000, len(a)))], axis=1)
    return [float(10**v) for v in (np.mean(delta), *np.quantile(bootstrap, [0.025, 0.975]))]


def summarize(problem, method, lr, losses, baseline, config):
    relative = losses / losses[0:1]
    reached = relative <= 1e-3
    first = np.where(reached.any(axis=0), reached.argmax(axis=0), np.inf)
    final = losses[-1]
    median = np.median(final)
    with np.errstate(invalid="ignore"):
        q25, q75 = np.quantile(final, [0.25, 0.75])
    q25, q75 = np.nan_to_num([q25, q75], nan=np.inf, posinf=np.inf)
    base_rel = baseline[-1] / baseline[0]
    ratio, lo, hi = paired_bootstrap_ratio(relative[-1], base_rel)
    a = np.maximum(relative[-1], 1e-16)
    b = np.maximum(base_rel, 1e-16)
    wins = np.mean(a < b * (1 - 1e-8))
    ties = np.mean(np.isclose(a, b, rtol=1e-8, atol=0))
    return dict(problem=problem.name, dimension=problem.d, method=method, lr=float(lr),
                median_final_gap=float(median), q25=float(q25), q75=float(q75),
                median_relative_gap=float(np.median(relative[-1])),
                ratio_to_baseline=ratio, ratio_ci_low=lo, ratio_ci_high=hi,
                paired_win_fraction=float(wins), paired_tie_fraction=float(ties),
                successes_1e3=int(np.sum(np.isfinite(first))),
                median_evals_to_1e3=float(np.median(first) * 2 * config["pairs"]),
                failures=int(np.sum(~np.isfinite(final))))


def sanity_checks():
    # These verify identities at the heart of the estimator, not code mirrors.
    rng = np.random.default_rng(8)
    d, lam, n = 6, 12.0, 200000
    u = rng.normal(size=d)
    u /= norm(u)
    a = d / (d - 1 + lam)
    C = a * (np.eye(d) + (lam - 1) * np.outer(u, u))
    assert np.isclose(np.trace(C), d)
    eig = np.linalg.eigvalsh(C)
    assert np.isclose(eig[-1] / eig[0], lam)
    z = rng.normal(size=(n, d))
    eps = np.sqrt(a) * (z + (np.sqrt(lam) - 1) * (z @ u)[:, None] * u)
    exact = rng.normal(size=d)
    raw = np.mean((eps @ exact)[:, None] * eps, axis=0)
    corrected = np.linalg.solve(C, raw)
    assert norm(raw - C @ exact) / norm(C @ exact) < 0.015
    assert norm(corrected - exact) / norm(exact) < 0.025
    problem = Problem("minibatch_regression")
    idx = rng.integers(0, len(problem.y), size=(2, problem.data_batch))
    ab, yb = problem.A[idx], problem.y[idx]
    batch = (np.einsum("sbi,sbj->sij", ab, ab) / problem.data_batch,
             np.einsum("sbi,sb->si", ab, yb) / problem.data_batch,
             0.5 * np.mean(yb**2, axis=-1))
    pts = rng.normal(size=(3, 2, 4, problem.d))
    direct = 0.5 * np.mean((np.einsum("lski,sbi->lskb", pts, ab) - yb[None, :, None, :])**2, axis=-1)
    assert np.allclose(problem.oracle(pts, batch), direct, rtol=1e-12, atol=1e-12)
    # sigma cancels exactly in a noise-free quadratic antithetic estimator.
    config = dict(steps=20, pairs=8, beta=0.9, warmup=5, lambda_max=1,
                  sigma0=0.1, cos_power=2, sigma_floor_ratio=0.05)
    sphere = Problem("sphere")
    l0, _ = run(sphere, "isotropic", [99, 100], [0.05], config)
    l1, _ = run(sphere, "adaptive", [99, 100], [0.05], config)
    assert np.allclose(l0, l1, rtol=1e-11, atol=1e-12)
    return {"covariance_trace": float(np.trace(C)), "variance_ratio": float(eig[-1] / eig[0]),
            "raw_mean_relative_error": float(norm(raw - C @ exact) / norm(C @ exact)),
            "corrected_mean_relative_error": float(norm(corrected - exact) / norm(exact)),
            "mini_batch_oracle_verified": True, "lambda_one_quadratic_equivalence": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--tune-seeds", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--lambda-max", type=float, default=16.0)
    parser.add_argument("--update-interval", type=int, default=1)
    parser.add_argument("--cosine-lag", type=int, default=None)
    parser.add_argument("--lambda-rule", choices=["power", "threshold", "ema_excess", "axis_squared"], default="power")
    parser.add_argument("--cos-power", type=float, default=2.0)
    parser.add_argument("--problems", nargs="+", default=["sphere", "ellipsoid", "rosenbrock", "quartic", "minibatch_regression", "noisy_sphere"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    checks = sanity_checks()
    print("Sanity checks:", json.dumps(checks), flush=True)
    if args.check_only:
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(steps=args.steps, pairs=args.pairs, beta=0.9, warmup=10,
                  lambda_max=args.lambda_max, sigma0=0.1, cos_power=args.cos_power,
                  update_interval=args.update_interval,
                  cosine_lag=args.cosine_lag if args.cosine_lag is not None else args.update_interval,
                  lambda_rule=args.lambda_rule,
                  sigma_floor_ratio=0.05, tune_seeds=list(range(100, 100 + args.tune_seeds)),
                  test_seeds=list(range(1000, 1000 + args.seeds)),
                  lr_multipliers=(0.0003125 * 2.0**np.arange(16)).tolist(),
                  problems=args.problems, methods=args.methods, checks=checks,
                  numpy_version=np.__version__,
                  budget_note="2*pairs training oracle calls per step. Full-objective diagnostics excluded; never fed to optimizer. Regression: 64 examples per oracle.",
                  tuning_rule="Minimum median final log10 relative gap, floored at 1e-16; within 0.05 log10 units select lowest median log-loss AUC.")
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summaries, tune_rows, matching_rows = [], [], []
    start = time.perf_counter()
    for pname in args.problems:
        problem = Problem(pname)
        rates = np.asarray(config["lr_multipliers"]) / problem.lr_scale
        selected, test_losses = {}, {}
        for method in args.methods:
            losses, _ = run(problem, method, config["tune_seeds"], rates, config)
            idx, final, auc = choose_lr(losses)
            selected[method] = float(rates[idx])
            for i, rate in enumerate(rates):
                tune_rows.append(dict(problem=pname, method=method, lr=float(rate),
                                      median_final_log10_relative=float(final[i]),
                                      median_log10_auc=float(auc[i]), selected=i == idx))
            print(f"{pname:22s} {method:12s} tune lr={rates[idx]:.6g} score={final[idx]:.3f} boundary={idx in (0, len(rates)-1)} elapsed={time.perf_counter()-start:.1f}s", flush=True)
        for method in args.methods:
            losses, trace = run(problem, method, config["test_seeds"], [selected[method]], config, diagnostics=True)
            test_losses[method] = losses[:, 0, :]
            np.savez_compressed(out / f"{pname}__{method}.npz", losses=losses[:, 0, :],
                                lr=selected[method], seeds=config["test_seeds"],
                                **{key: value[:, 0, :] for key, value in trace.items()})
        base = test_losses["isotropic"]
        for method in args.methods:
            row = summarize(problem, method, selected[method], test_losses[method], base, config)
            summaries.append(row)
            print(f"{pname:22s} {method:12s} TEST median={row['median_final_gap']:.5g} ratio={row['ratio_to_baseline']:.4g} successes={row['successes_1e3']}/{args.seeds}", flush=True)
        # Additional control at the independently tuned baseline learning rate.
        for method in [m for m in ("sigma_only", "shape_only", "adaptive", "corrected") if m in args.methods]:
            losses, _ = run(problem, method, config["test_seeds"], [selected["isotropic"]], config)
            row = summarize(problem, method, selected["isotropic"], losses[:, 0, :], base, config)
            matching_rows.append(row)
        for filename, rows in (("summary.csv", summaries), ("tuning.csv", tune_rows), ("same_lr_summary.csv", matching_rows)):
            if rows:
                with (out / filename).open("w", newline="", encoding="utf-8-sig") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    config["runtime_seconds"] = time.perf_counter() - start
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Done. Output: {out.resolve()} ({config['runtime_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
