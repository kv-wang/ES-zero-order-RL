#!/usr/bin/env python
"""CPU tests for the adaptive-κ tilt helpers in es_train_axis.py. No GPU, no vLLM.

What has to hold before spending ~19 GPU-hours on an arm:
  1. the driver's ζ_i is the SAME draw AxisWorker.es_set_tilt_member makes for member seed i,
     otherwise corr(z, ζ) correlates fitness with numbers the members never saw;
  2. the κ map hits its endpoints, is monotone decreasing in the signal, and returns κ_max
     before any signal exists;
  3. the signal recovers a planted fitness/ζ correlation and is ~0 without one.

Run:  <es-python> es_bench/axis_probe/tests/test_tilt_adaptive.py
"""
import os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from es_train_axis import tilt_zeta, tilt_momentum_signal, tilt_adaptive_kappa  # noqa: E402
from es_train_axis import AxisEstimate, axis_schedule_estimate, axis_schedule_lambda  # noqa: E402


def worker_zeta(seed):
    """Verbatim copy of the ζ draw in AxisWorker.es_set_tilt_member / es_commit_update_axis."""
    gen_zeta = torch.Generator(device="cpu")
    gen_zeta.manual_seed(int(seed) + 1)
    return torch.randn(1, generator=gen_zeta).item()


def test_zeta_matches_worker():
    import random
    prng = random.Random(0)
    seeds = [prng.randrange(2**31 - 1) for _ in range(300)]
    assert all(tilt_zeta(s) == worker_zeta(s) for s in seeds)


def test_kappa_map():
    kmax, kmin, lo, hi = 0.05, 0.01, 0.0, 0.5
    f = lambda c: tilt_adaptive_kappa(c, kmax, kmin, lo, hi)
    assert f(None) == kmax                         # no signal yet
    assert f(-0.7) == kmax and f(lo) == kmax       # weak/negative -> κ_max
    assert f(0.9) == kmin and f(hi) == kmin        # strong -> κ_min
    assert abs(f(0.25) - 0.03) < 1e-12             # midpoint is linear
    grid = np.linspace(-1, 1, 201)
    ks = [f(c) for c in grid]
    assert all(b <= a + 1e-15 for a, b in zip(ks, ks[1:]))   # monotone non-increasing


def test_kappa_map_inverted():
    kmax, kmin, lo, hi = 0.05, 0.01, 0.0, 0.5
    f = lambda c: tilt_adaptive_kappa(c, kmax, kmin, lo, hi, invert=True)
    assert f(None) == kmax                         # same start as the default map
    assert f(-0.7) == kmin and f(lo) == kmin       # weak/negative -> κ_min
    assert f(0.9) == kmax and f(hi) == kmax        # strong -> κ_max
    assert abs(f(0.25) - 0.03) < 1e-12
    grid = np.linspace(-1, 1, 201)
    ks = [f(c) for c in grid]
    assert all(b >= a - 1e-15 for a, b in zip(ks, ks[1:]))   # monotone non-decreasing
    # mirror image of the default map about the midpoint
    g = lambda c: tilt_adaptive_kappa(c, kmax, kmin, lo, hi)
    assert all(abs(f(c) + g(c) - (kmax + kmin)) < 1e-12 for c in grid)


def test_signal_recovers_planted_correlation():
    rng = np.random.default_rng(0)
    N = 30
    zeta = rng.standard_normal(N)
    # fitness responds to the m̂ displacement -> strong positive corr
    f = 0.8 * zeta + 0.3 * rng.standard_normal(N)
    z = (f - f.mean()) / f.std()
    assert tilt_momentum_signal(z, zeta) > 0.8
    # fitness ignores m̂ -> corr ~ N(0, 1/sqrt(N-1)); average over many draws ~ 0
    null = [tilt_momentum_signal(rng.standard_normal(N), rng.standard_normal(N)) for _ in range(2000)]
    assert abs(np.mean(null)) < 0.02 and 0.15 < np.std(null) < 0.23


def test_signal_degenerate():
    assert tilt_momentum_signal([0.0] * 30, list(range(30))) is None      # all members tied
    assert tilt_momentum_signal([1.0, -1.0], [0.3, 0.1]) is None          # N < 3


def test_axis_estimate_recovers_planted_moments():
    rng = np.random.default_rng(72)
    n = 160000
    zeta = rng.standard_normal(n)
    lam, sigma = 1.2, 0.3
    displacement = sigma * (rng.standard_normal(n) + lam * zeta)
    fitness = 2 * displacement + 0.2 * displacement**2 + 0.5 * rng.standard_normal(n)
    estimate = axis_schedule_estimate(fitness, iter(zeta), lam, sigma)
    np.testing.assert_allclose(estimate, [2, 0.4, 0.5], atol=0.06)
    np.testing.assert_allclose(axis_schedule_estimate(-fitness + 3, iter(zeta), lam, sigma), estimate)
    assert axis_schedule_estimate(np.ones(12), iter(zeta[:12]), lam, sigma) is None
    assert axis_schedule_estimate(fitness, iter(zeta), 0, sigma) is None


def test_axis_schedule_compares_error_and_progress():
    def choose(estimate, step=1):
        return axis_schedule_lambda(estimate, 30, 1.0, 0.01, 2**0.5, step)

    assert choose(None, -1) == choose(None, 1) == 0
    assert choose(None, 0) == choose(None, 8) == 1
    assert choose(AxisEstimate(1, 1, 0)) == 0
    assert choose(AxisEstimate(1, 1, 6**0.5)) == 1
    assert choose(AxisEstimate(1, 1000, 6**0.5)) == 0


def test_regression_recovers_loss_derivatives():
    from es_train_axis import fit_regression_tilt
    z = np.linspace(-1, 2, 24)
    design = np.column_stack((np.ones(z.size), z, z**2 - 1))
    # Add residuals orthogonal to the three regressors with known residual std.
    residual = z**3 - design @ np.linalg.lstsq(design, z**3, rcond=None)[0]
    residual *= np.sqrt(z.size - 3) / np.linalg.norm(residual)
    for sigma, lam in [(0.2, 1), (0.5, 2)]:
        radius = sigma * lam
        loss = 0.4 - radius * z + 1.5 * radius**2 * (z**2 - 1) + sigma * residual
        fit = fit_regression_tilt(-loss, iter(z), sigma, lam)
        np.testing.assert_allclose(fit, [-1, 3, sigma, 0.5], atol=1e-12)
    assert fit_regression_tilt(np.ones(24), z, 1, 2) is None
    assert fit_regression_tilt(z, np.ones(24), 1, 2) is None
    assert fit_regression_tilt(z, z, 1, 0) is None


def test_regression_lambda_monotonic():
    from es_train_axis import regression_tilt_lambda
    schedule = lambda q, h: regression_tilt_lambda(q, h, 1, 0.5, 2)
    assert 0.5 == schedule(0, 3) < schedule(0.2, 3) < schedule(0.8, 3)
    assert schedule(0.8, 3) < schedule(0.8, 1) < schedule(0.8, 0) < schedule(1, 0) == 2


def test_momentum_cosine_schedule():
    from es_train_axis import momentum_cosine_kappa, momentum_cosine_signal, kappa_to_lambda
    schedule = lambda c: momentum_cosine_kappa(c, 0.05, 0.01)
    assert schedule(None) == schedule(-1) == schedule(0) == 0.01
    assert abs(schedule(0.5) - 0.03) < 1e-12
    assert schedule(1) == 0.05
    lambdas = [kappa_to_lambda(schedule(c), 100) for c in np.linspace(0, 1, 21)]
    assert all(b > a for a, b in zip(lambdas, lambdas[1:]))
    # Combine dot products and squared norms before normalizing across shards.
    shards = [dict(momentum_old_sq=9, momentum_new_sq=0, momentum_dot=0),
              dict(momentum_old_sq=0, momentum_new_sq=16, momentum_dot=0)]
    assert momentum_cosine_signal(shards) == 0
    assert momentum_cosine_signal([dict(momentum_old_sq=0, momentum_new_sq=1,
                                        momentum_dot=0)]) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("ALL PASS")
