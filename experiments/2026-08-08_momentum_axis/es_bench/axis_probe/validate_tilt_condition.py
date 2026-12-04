#!/usr/bin/env python
'''Check thm:when (Theory/ES_dimension_revised.tex) on 3B countdown.

At one fixed point x (momentum built by --warm vanilla steps) and one fixed CRN batch measure
  f0 = f(x);  g_p, h_p from f(x +- s*p_hat);  trH = mean_i [f(x+sigma xi_i)+f(x-sigma xi_i)-2 f0]/sigma^2;
  Gamma from corr(z, eta) of the tilt members;  tau from the split-half rho of the vanilla members;
  psi = (h_p/trH) / (g_p^2/|g|^2).
Then compare the predicted R (thm:when) with the MEASURED paired descent: one vanilla step vs one tilt step,
same seeds xi_i, same alpha, scored on a held-out batch, repeated --reps times.
x is restored by committing the negated coefficients (noise is regenerated from the seeds) and the momentum
buffer is never advanced (mom_beta=None). Uses only existing AxisWorker RPCs.
'''
import argparse, json, math, random, sys
import numpy as np


# ---- SECTION 1: setup ----
def setup(a):
    '''Mirror es_train_axis.py:296-351 (countdown, vanilla/tilt path). Returns a namespace c with:
    llm, sp, mini_batch, mk_prompt, row_reward, train, d, N, alpha, sigma.
    If the card is still shared, lower --gpu_mem_util / --mini_batch (the fp32 base + momentum copies sit outside vLLM util).'''
    import os, types
    os.environ['CUDA_VISIBLE_DEVICES'] = str(getattr(a, 'gpu', 0))
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    os.environ.setdefault('VLLM_LOGGING_LEVEL', 'WARNING')
    here = os.path.dirname(os.path.abspath(__file__))              # axis_probe/
    sys.path.insert(0, os.path.dirname(os.path.dirname(here)))     # the folder that contains es_bench/
    sys.path.insert(0, os.path.join(here, 'src'))                  # config.py
    import config as C
    from vllm import LLM, SamplingParams
    from es_bench import data_countdown as dc
    train, _ = dc.load_split()                                     # rows [300:], disjoint from the pinned eval slice
    llm = LLM(model=C.MODEL, dtype=C.DTYPE, gpu_memory_utilization=getattr(a, 'gpu_mem_util', 0.70),
              max_model_len=4096, enforce_eager=False, disable_log_stats=True,
              enable_prefix_caching=False, tensor_parallel_size=1,
              worker_extension_cls='es_bench.axis_probe.src.axis_worker.AxisWorker')
    sp = SamplingParams(temperature=0.0, max_tokens=getattr(a, 'max_tokens', 2048), seed=42, stop=C.STOP)
    llm.collective_rpc('es_snapshot_base')
    llm.collective_rpc('es_mom_init')                              # momentum buffer for the tilt direction
    return types.SimpleNamespace(
        llm=llm, sp=sp, mini_batch=getattr(a, 'mini_batch', 64),
        mk_prompt=lambda r: r['context'], row_reward=lambda text, r: dc.reward(text, r),
        train=train, d=llm.collective_rpc('es_param_count')[0], N=a.N,
        alpha=getattr(a, 'alpha', 5e-4), sigma=getattr(a, 'sigma', 1e-3))


# ---- SECTION 2: primitives over existing RPCs ----
def fit(c, prompts, rows):
    '''mean reward of the CURRENT live weights on (prompts, rows).'''
    r = []
    for s in range(0, len(prompts), c.mini_batch):
        outs = c.llm.generate(prompts[s:s + c.mini_batch], c.sp, use_tqdm=False)
        r += [c.row_reward(o.outputs[0].text, x) for o, x in zip(outs, rows[s:s + c.mini_batch])]
    return float(np.mean(r))


def f_base(c, prompts, rows):
    c.llm.collective_rpc('es_restore_base')
    return fit(c, prompts, rows)


def f_mom(c, coef, prompts, rows):
    '''f(x + coef * m) with m the raw (un-normalised) momentum buffer.'''
    c.llm.collective_rpc('es_set_axis_member', args=(coef, 'mom'))
    return fit(c, prompts, rows)


def mom_norm(c):
    return c.llm.collective_rpc('es_axis_norm', args=('mom',))[0]


def commit(c, seeds, z, alpha, lam, mn, sign=1):
    '''x += sign * alpha/N * sum z_i (xi_i + lam*zeta_i*m_hat). sign=-1 undoes it. Does not advance momentum.'''
    coeffs = ((sign * alpha / len(seeds)) * np.asarray(z)).tolist()
    tp = {'lam': lam, 'mom_norm': mn} if lam > 0 else None
    return c.llm.collective_rpc('es_commit_update_axis', args=(seeds, coeffs, 0.0, None, None, tp))[0]


def members(c, seeds, sigma, lam, mn, prompts, rows):
    '''fitness of every member (tilt if lam>0, else vanilla) on the shared batch.'''
    out = []
    for sd in seeds:
        c.llm.collective_rpc('es_set_tilt_member', args=(sd, sigma, lam, mn))
        out.append(fit(c, prompts, rows))
    return np.array(out)


# ---- SECTION 3: build momentum, then measure at the fixed point ----
def draw_batch(c, rng, B):
    batch = [c.train[rng.randrange(len(c.train))] for _ in range(B)]
    return [c.mk_prompt(b) for b in batch], batch


def warm_momentum(c, steps, B, seed=0, beta=0.9):
    '''Run `steps` ordinary vanilla ES steps (lam=0 members, fresh batch and seeds each step) and advance the
    momentum buffer with mom_beta=beta, exactly as the tilt path does, so ||m||>0 afterwards. Returns ||m||.'''
    rng = random.Random(seed)
    for t in range(steps):
        prompts, batch = draw_batch(c, rng, B)
        seeds = [rng.randrange(2 ** 31 - 1) for _ in range(c.N)]
        f = members(c, seeds, c.sigma, 0.0, 0.0, prompts, batch)
        z = (f - f.mean()) / (f.std() + 1e-8)
        coeffs = ((c.alpha / len(seeds)) * z).tolist()
        c.llm.collective_rpc('es_commit_update_axis', args=(seeds, coeffs, 0.0, None, beta, None))
        print(f'[warm] step {t} fit_mean={f.mean():.4f} fit_std={f.std():.4f} ||m||={mom_norm(c):.4g}', flush=True)
    return mom_norm(c)


def fit_vec(c, prompts, rows):
    '''per-question reward vector of the CURRENT live weights.'''
    r = []
    for s in range(0, len(prompts), c.mini_batch):
        outs = c.llm.generate(prompts[s:s + c.mini_batch], c.sp, use_tqdm=False)
        r += [c.row_reward(o.outputs[0].text, x) for o, x in zip(outs, rows[s:s + c.mini_batch])]
    return np.asarray(r, dtype=np.float64)


def members_vec(c, seeds, sigma, lam, mn, prompts, rows):
    '''N x B matrix of per-question rewards, one row per member (tilt if lam>0 else vanilla).'''
    out = []
    for sd in seeds:
        c.llm.collective_rpc('es_set_tilt_member', args=(sd, sigma, lam, mn))
        out.append(fit_vec(c, prompts, rows))
    return np.stack(out)


def tilt_zeta(seed):
    '''same draw as AxisWorker.es_set_tilt_member (CPU generator, seed+1).'''
    import torch
    g = torch.Generator(device='cpu')
    g.manual_seed(int(seed) + 1)
    return torch.randn(1, generator=g).item()


def split_half_rho(R, nrng, splits=20):
    '''mean Pearson corr between member scores on two disjoint halves of the B questions. R is N x B.'''
    B = R.shape[1]
    vals = []
    for _ in range(splits):
        perm = nrng.permutation(B)
        h1, h2 = R[:, perm[:B // 2]].mean(1), R[:, perm[B // 2:]].mean(1)
        if h1.std() < 1e-12 or h2.std() < 1e-12:
            continue
        vals.append(np.corrcoef(h1, h2)[0, 1])
    return float(np.mean(vals)) if vals else float('nan')


def measure_point(c, prompts, rows, seeds, s_list, kappa, nrng):
    '''Measure (f0, g_p, h_p, trH, G, rho, tau, psi, Gamma, Xi) at the current x on one CRN batch. Loss f = -reward.
    g_p=(f+ - f-)/(2s), h_p=(f+ + f- - 2 f0)/s^2 at displacement s along m_hat (coef=s/||m||);
    trH ~ 2(mean_i f_i - f0)/sigma^2 (vanilla members; the linear term averages out);
    G=|g|^2 ~ R*Var_i(f_i)/sigma^2 with R=2rho/(1+rho) (Spearman-Brown; ignores the sigma^4 curvature term in Var);
    tau=(1-rho)/(4 rho); Gamma_direct=lam^2 g_p^2/G; Gamma_corr=(1+2tau)c^2/(1-c^2) from tilt members, c^2 null-corrected.'''
    sigma, d, N = c.sigma, c.d, len(seeds)
    c.llm.collective_rpc('es_restore_base')
    f0 = -float(fit_vec(c, prompts, rows).mean())
    mn = mom_norm(c)
    if mn <= 0:
        raise RuntimeError('momentum buffer is empty; run warm_momentum first')
    gps, hps = [], []
    for s in s_list:
        c.llm.collective_rpc('es_set_axis_member', args=(s / mn, 'mom'))
        fp = -float(fit_vec(c, prompts, rows).mean())
        c.llm.collective_rpc('es_set_axis_member', args=(-s / mn, 'mom'))
        fm = -float(fit_vec(c, prompts, rows).mean())
        gps.append((fp - fm) / (2 * s))
        hps.append((fp + fm - 2 * f0) / s ** 2)
    g_p, h_p = float(np.mean(gps)), float(np.mean(hps))
    Rv = members_vec(c, seeds, sigma, 0.0, 0.0, prompts, rows)
    fi = -Rv.mean(1)
    # trH from antithetic members: f(x+s xi)+f(x-s xi)-2f(x) = sigma^2 xi'H xi + O(sigma^4), so the sigma g'xi term
    # cancels exactly instead of only on average (with N=30 its sd sigma|g|/sqrt(N) would swamp sigma^2 trH/2).
    fn = -members_vec(c, seeds, -sigma, 0.0, 0.0, prompts, rows).mean(1)
    trH = float(np.mean(fi + fn - 2.0 * f0)) / sigma ** 2
    rho = split_half_rho(Rv, nrng)
    ok = np.isfinite(rho) and rho > 1e-3
    Rsb = 2 * rho / (1 + rho) if ok else float('nan')
    tau = (1 - rho) / (4 * rho) if ok else float('inf')
    G = Rsb * float(fi.var()) / sigma ** 2 if ok else float('nan')
    lam2 = kappa * d / (1.0 - kappa)
    lam = math.sqrt(lam2)
    psi = (h_p / trH) / (g_p ** 2 / G) if (ok and trH > 0 and g_p != 0) else float('nan')
    Gamma = lam2 * g_p ** 2 / G if ok else float('nan')
    Xi = lam2 * h_p / trH if trH > 0 else float('nan')
    Rt = members_vec(c, seeds, sigma, lam, mn, prompts, rows)
    ft = -Rt.mean(1)
    z = (ft - ft.mean()) / (ft.std() + 1e-12)
    zet = np.array([tilt_zeta(s) for s in seeds])
    cc = float(np.corrcoef(z, zet)[0, 1]) if ft.std() > 1e-12 else float('nan')
    c2 = max(cc ** 2 - 1.0 / (N - 1), 0.0) if np.isfinite(cc) else float('nan')
    Gamma_corr = (1 + 2 * tau) * c2 / (1 - c2) if (ok and np.isfinite(c2) and c2 < 1) else float('nan')
    return dict(f0=f0, mom_norm=mn, g_p=g_p, h_p=h_p, gp_each=gps, hp_each=hps, trH=trH, G=G, rho=rho, tau=tau,
                psi=psi, Gamma=Gamma, Gamma_corr=Gamma_corr, corr_tilt=cc, Xi=Xi, lam=lam, kappa=kappa,
                f_vanilla_mean=float(fi.mean()), f_tilt_mean=float(ft.mean()))


# ---- SECTION 4: paired descent test ----
def paired_descent(c, reps, alpha, kappa, B, B_eval, seed=1):
    '''Paired one-step test at the fixed point x (momentum buffer is never advanced here).
    Per rep: fresh seeds + fresh member batch (B) + fresh held-out batch (B_eval). Vanilla and tilt members share the
    seeds xi_i and the batch; each arm commits ONE step with the SAME alpha, is scored on the SAME held-out batch, then
    is undone with commit(sign=-1). gain = reward(after) - reward(before) on held-out (positive = better).
    A drift check re-scores held-out after each undo; |drift| should be ~0 (greedy decoding, same batch).'''
    rng = random.Random(seed)
    lam = math.sqrt(kappa * c.d / (1.0 - kappa))
    out = []
    for r in range(reps):
        prompts, batch = draw_batch(c, rng, B)
        hp_, hb_ = draw_batch(c, rng, B_eval)
        seeds = [rng.randrange(2 ** 31 - 1) for _ in range(c.N)]
        mn = mom_norm(c)
        c.llm.collective_rpc('es_restore_base')
        base = float(fit_vec(c, hp_, hb_).mean())
        rec = dict(rep=r, base_heldout=base)
        for name, l in (('vanilla', 0.0), ('tilt', lam)):
            f = members(c, seeds, c.sigma, l, mn, prompts, batch)
            z = (f - f.mean()) / (f.std() + 1e-8)
            commit(c, seeds, z, alpha, l, mn, sign=1)
            after = float(fit_vec(c, hp_, hb_).mean())
            commit(c, seeds, z, alpha, l, mn, sign=-1)
            c.llm.collective_rpc('es_restore_base')
            back = float(fit_vec(c, hp_, hb_).mean())
            rec[name] = dict(gain=after - base, after=after, drift=back - base, fit_mean=float(f.mean()),
                             fit_std=float(f.std()), n_eff=float((z.sum() ** 2) / max((z ** 2).sum(), 1e-12)))
        rec['paired_diff'] = rec['tilt']['gain'] - rec['vanilla']['gain']
        print(f"[paired] rep {r} base={base:.4f} vanilla_gain={rec['vanilla']['gain']:+.4f} "
              f"tilt_gain={rec['tilt']['gain']:+.4f} diff={rec['paired_diff']:+.4f} "
              f"drift(v,t)=({rec['vanilla']['drift']:+.4f},{rec['tilt']['drift']:+.4f})", flush=True)
        out.append(rec)
    return out


def predicted_R(psi, Gamma, tau, m):
    '''thm:when: R = (1+tau)(1+Gamma)^2 / ((m+2) psi Gamma^2 + (1+psi(1+tau)) Gamma + (1+tau)).'''
    return (1 + tau) * (1 + Gamma) ** 2 / ((m + 2) * psi * Gamma ** 2 + (1 + psi * (1 + tau)) * Gamma + (1 + tau))


def psi_threshold(Gamma, tau, m):
    return ((1 + 2 * tau) + (1 + tau) * Gamma) / ((m + 2) * Gamma + 1 + tau)


# ---- SECTION 5: main ----
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--warm', type=int, default=5)
    p.add_argument('--reps', type=int, default=8)
    p.add_argument('--N', type=int, default=30)
    p.add_argument('--B', type=int, default=100)
    p.add_argument('--kappa', type=float, default=0.05)
    p.add_argument('--B_eval', type=int, default=200, help='held-out questions per rep for scoring the step')
    p.add_argument('--alpha', type=float, default=5e-4)
    p.add_argument('--sigma', type=float, default=1e-3)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--gpu_mem_util', type=float, default=0.70,
                   help='lower this (and --mini_batch) if another run still holds the card')
    p.add_argument('--mini_batch', type=int, default=64)
    p.add_argument('--max_tokens', type=int, default=2048)
    p.add_argument('--s_list', type=float, nargs='+', default=[10.0, 20.0],
                   help='displacement norms s along m_hat for the +-s finite differences (g_p, h_p). '
                        'Keep s comparable to the tilt displacement lam*sigma (~13 at kappa=0.05, sigma=1e-3, d=3.09e9); '
                        'much smaller s makes f+ - f- vanish under 0/1 reward quantisation (resolution 1/B).')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    a = p.parse_args()

    c = setup(a)
    nrng = np.random.default_rng(a.seed)
    mn = warm_momentum(c, a.warm, a.B, seed=a.seed)
    print(f'[main] d={c.d} N={c.N} ||m||={mn:.4g} kappa={a.kappa}', flush=True)

    rng = random.Random(a.seed + 100)
    prompts, batch = draw_batch(c, rng, a.B)
    seeds = [rng.randrange(2 ** 31 - 1) for _ in range(c.N)]
    meas = measure_point(c, prompts, batch, seeds, a.s_list, a.kappa, nrng)
    print('[measure] ' + json.dumps({k: v for k, v in meas.items() if not isinstance(v, list)}), flush=True)

    pred = {}
    G, ps, ta = meas['Gamma'], meas['psi'], meas['tau']
    # psi <= 0 (h_p <= 0 or g_p, trH of opposite sign) is outside thm:when's domain: with 0/1 reward the measured
    # curvature can be negative, and 'psi < threshold' would then be trivially true. Report it instead of predicting.
    if all(np.isfinite(x) for x in (G, ps, ta)) and G > 0 and ps > 0:
        pred = dict(R=predicted_R(ps, G, ta, c.N), psi_threshold=psi_threshold(G, ta, c.N),
                    tilt_better_predicted=bool(ps < psi_threshold(G, ta, c.N)))
    else:
        pred = dict(skipped=True, reason='non-finite measurement or psi<=0 (h_p<=0): thm:when not applicable',
                    Gamma=G, psi=ps, tau=ta)
    print('[predict] ' + json.dumps(pred), flush=True)

    reps = paired_descent(c, a.reps, a.alpha, a.kappa, a.B, a.B_eval, seed=a.seed + 1)
    diffs = np.array([r['paired_diff'] for r in reps])
    se = float(diffs.std(ddof=1) / math.sqrt(len(diffs))) if len(diffs) > 1 else float('nan')
    summ = dict(mean_vanilla_gain=float(np.mean([r['vanilla']['gain'] for r in reps])),
                mean_tilt_gain=float(np.mean([r['tilt']['gain'] for r in reps])),
                mean_paired_diff=float(diffs.mean()), se_paired_diff=se,
                tilt_better_measured=bool(diffs.mean() > 0),
                significant_2se=bool(np.isfinite(se) and abs(diffs.mean()) > 2 * se))
    print('[result] ' + json.dumps(summ), flush=True)
    with open(a.out, 'w') as fh:
        json.dump(dict(args=vars(a), measure=meas, predict=pred, reps=reps, summary=summ), fh, indent=1)
    print(f'[done] -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
