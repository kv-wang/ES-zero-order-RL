"""CPU smoke test for validate_tilt_condition.py: no GPU, no vLLM.

Replaces setup() with a fake LLM whose "model" is a parameter vector x in R^d and whose per-question reward is
    r_q(x) = -f(x) + gamma * n_q(x),   f(x) = 1/2 (x - x*)' H (x - x*),
with n_q(x) a deterministic pseudo-random N(0,1) keyed on (x, q) -- deterministic given the weights, like greedy
decoding, and independent across members. The fake collective_rpc implements the AxisWorker calls the script uses
with the same semantics (fp64 instead of fp32). Because x is known, the script's measurements can be compared
with the true g_p, h_p, tr(H), |g|^2, psi, Gamma at the measurement point.

Rewards are continuous here, not 0/1, so this checks the code path and the estimators, not the 3B result.

    /root/miniconda3/envs/es/bin/python tests/smoke_validate_tilt_condition.py
"""
import hashlib, json, math, os, sys, tempfile, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import validate_tilt_condition as V   # noqa: E402

D, GAMMA = 2000, 0.02


class _Out:
    def __init__(self, text):
        self.outputs = [types.SimpleNamespace(text=text, token_ids=[0])]


class FakeLLM:
    def __init__(self, rng):
        lam = np.where(np.arange(D) < 200, 1.0, 0.01)          # low effective rank: tr(H)/L ~ 218 << d
        self.h = lam
        self.xstar = np.zeros(D)
        self.base = rng.standard_normal(D) * 0.5
        self.live = self.base.copy()
        self.mom = np.zeros(D)        # real setup() calls es_mom_init; fake_setup replaces setup(), so start at zero

    def f(self, x):
        e = x - self.xstar
        return 0.5 * float(np.sum(self.h * e * e))

    def grad(self, x):
        return self.h * (x - self.xstar)

    def generate(self, prompts, sp, use_tqdm=False):
        key = hashlib.sha1(np.round(self.live, 9).tobytes()).digest()   # rounded: +delta-delta must give the same 'weights'
        fx = self.f(self.live)
        out = []
        for p in prompts:
            q = int(p[1:])
            seed = int.from_bytes(hashlib.sha1(key + q.to_bytes(4, 'little')).digest()[:8], 'little')
            out.append(_Out(repr(-fx + GAMMA * np.random.default_rng(seed).standard_normal())))
        return out

    def _xi(self, seed):
        return np.random.default_rng(int(seed)).standard_normal(D)

    def collective_rpc(self, name, args=()):
        if name == 'es_snapshot_base':
            return [True]
        if name == 'es_mom_init':
            self.mom = np.zeros(D); return [True]
        if name == 'es_param_count':
            return [D]
        if name == 'es_restore_base':
            self.live = self.base.copy(); return [True]
        if name == 'es_axis_norm':
            return [float(np.linalg.norm(self.mom))]
        if name == 'es_set_axis_member':
            coef, which = args
            assert which == 'mom'
            self.live = self.base + float(coef) * self.mom; return [True]
        if name == 'es_set_tilt_member':
            seed, sigma, lam, mn = args
            pert = float(sigma) * self._xi(seed)
            if lam != 0.0 and mn > 0.0:
                pert = pert + (lam * sigma * V.tilt_zeta(seed) / mn) * self.mom
            self.live = self.base + pert; return [True]
        if name == 'es_commit_update_axis':
            seeds, coeffs, s_axis, which, mom_beta, tp = args
            delta = np.zeros(D)
            for sd, cf in zip(seeds, coeffs):
                delta += cf * self._xi(sd)
            if tp is not None and tp['lam'] != 0.0 and tp['mom_norm'] > 0.0:
                mc = sum(cf * tp['lam'] * V.tilt_zeta(sd) / tp['mom_norm'] for sd, cf in zip(seeds, coeffs))
                delta += mc * self.mom
            self.base = self.base + delta
            self.live = self.base.copy()
            if mom_beta is not None:
                self.mom = mom_beta * self.mom + delta
            return [{'delta_sq': float(delta @ delta), 'axis_norm': 0.0, 'signed_disp': 0.0}]
        raise KeyError(name)


def main():
    rng = np.random.default_rng(0)
    llm = FakeLLM(rng)
    holder = {}

    def fake_setup(a):
        c = types.SimpleNamespace(
            llm=llm, sp=None, mini_batch=a.mini_batch, mk_prompt=lambda r: r['context'],
            row_reward=lambda text, r: float(text), train=[{'context': f'q{i}'} for i in range(5000)],
            d=D, N=a.N, alpha=a.alpha, sigma=a.sigma)
        holder['c'] = c
        return c

    true_at = {}
    orig_measure = V.measure_point

    def measure_and_record(c, prompts, rows, seeds, s_list, kappa, nrng):
        x = llm.base.copy()
        g = llm.grad(x); ph = llm.mom / np.linalg.norm(llm.mom)
        lam2 = kappa * D / (1 - kappa)
        G = float(g @ g); gp = float(ph @ g); hp = float(ph @ (llm.h * ph)); trH = float(llm.h.sum())
        true_at.update(g_p=gp, h_p=hp, trH=trH, G=G, psi=(hp / trH) / (gp ** 2 / G), Gamma=lam2 * gp ** 2 / G)
        return orig_measure(c, prompts, rows, seeds, s_list, kappa, nrng)

    V.setup = fake_setup
    V.measure_point = measure_and_record
    out = os.path.join(tempfile.mkdtemp(), 'smoke.json')
    sys.argv = ['x', '--warm', '3', '--reps', '4', '--N', '30', '--B', '100', '--B_eval', '100',
                '--kappa', '0.05', '--alpha', '0.02', '--sigma', '5e-2', '--s_list', '1.0', '2.0',
                '--mini_batch', '64', '--out', out]
    V.main()

    res = json.load(open(out))
    m = res['measure']
    # The per-member noise the estimator sees is the B-question MEAN, so the true tau is gamma^2/B, not gamma^2.
    B = res['args']['B']
    true_at['tau'] = (GAMMA ** 2 / B) / (2 * res['args']['sigma'] ** 2 * true_at['G'])
    print('\n=== measured vs true (fake quadratic) ===')
    for k in ('g_p', 'h_p', 'trH', 'G', 'tau', 'psi', 'Gamma'):
        print(f'{k:6s} measured={m[k]: .5g}   true={true_at[k]: .5g}')
    print('Gamma_corr (from corr(z,eta)) =', m['Gamma_corr'])
    t = true_at
    print('predicted with TRUE values: R=%.3f psi_threshold=%.4f tilt_better=%s' % (
        V.predicted_R(t['psi'], t['Gamma'], t['tau'], res['args']['N']),
        V.psi_threshold(t['Gamma'], t['tau'], res['args']['N']),
        t['psi'] < V.psi_threshold(t['Gamma'], t['tau'], res['args']['N'])))
    print('predict:', res['predict'])
    print('summary:', res['summary'])
    drift = [abs(r[a]['drift']) for r in res['reps'] for a in ('vanilla', 'tilt')]
    print('max |drift| after undo =', max(drift))
    assert max(drift) < 1e-9, 'undo did not restore x'
    print('SMOKE OK')


if __name__ == '__main__':
    main()
