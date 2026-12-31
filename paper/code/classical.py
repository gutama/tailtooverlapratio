"""Exact-state features and classical budgets for the canonical molecular cases.
Both tolerances use one sorted probability vector per case, and every solver uses the integrals
in data/integrals. TPM, SCI and the DMRG cost search are the routines of ../code/solvers.py, so
this script needs the full repository. For TPM on H10 at R >= 2 A the archived cutoffs are
checked by a run at those cutoffs instead of repeating the whole search, which takes hours.
The DMRG cost search is repeated for N2 only, the one molecule whose orbitals were ambiguous.
    python code/classical.py [names]
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from molecules import load_case
sys.path.append('../code')
import solvers
EPS = .0016


def spectrum(H):
    if H.shape[0] <= 3200:
        w, V = eigh(H.toarray())
        return w[0], w[1], w[-1], V[:, 0]
    v0 = np.random.default_rng(42).normal(size=H.shape[0])
    w, V = eigsh(H, k=8, which='SA', tol=1e-12, ncv=60, v0=v0)
    o = np.argsort(w)
    top = eigsh(H, k=1, which='LA', return_eigenvectors=False, tol=1e-10, v0=v0)[0]
    return w[o[0]], w[o[1]], top, V[:, o[0]]


def features(psi, ref, eps, width):
    p = np.sort(psi ** 2)[::-1]
    tail = np.r_[np.cumsum(p[::-1])[::-1], 0.]
    d2 = float(psi[ref] ** 2)
    first = lambda tol: int(np.flatnonzero(tail <= tol)[0])
    return dict(s_tpm=first(d2 * eps / width), s_skqd=first(eps / (4 * width)))


def run(name):
    t = time.time()
    old = json.loads(Path('data/cases/' + name + '.json').read_text())
    rel = json.loads(Path('data/extra/skqd_rel/' + name + '.json').read_text())
    c = load_case(name)
    H, ref = c['H'], c['ref']
    E0, E1, Emax, psi = spectrum(H)
    assert abs(E0 - old['E0']) < 1e-8 and abs(Emax - old['Emax']) < 1e-5
    width, gap, Eref = Emax - E0, E1 - E0, H[ref, ref]
    eps_rel = .01 * (Eref - E0)
    p = np.sort(psi ** 2)[::-1]
    out = dict(name=name, basis=c['basis'], dim=H.shape[0], E0=E0, E1=E1, Emax=Emax, gap=gap, Lambda=width,
               gamma=gap / width, E_ref=Eref, d2_ref=psi[ref] ** 2, l1=abs(psi).sum(), eps_relE=eps_rel,
               tau2_k100=p[100:].sum())
    out.update(features(psi, ref, EPS, width))
    out.update({k + '_relE': v for k, v in features(psi, ref, eps_rel, width).items()})
    targets = dict(e1=EPS, relE=eps_rel, gap4=gap / 4)
    traj = solvers.sci_cost(H, ref, E0, [min(targets.values())])[1]
    first = lambda rec, e: next(int(x) for x, err in rec if err <= e)
    out['sci_traj'] = traj.tolist()
    for lab, e in targets.items():
        out['cost_sci_' + lab] = first(traj, e) if lab != 'gap4' or gap > 1e-9 else None
    window = int(min(20000, max(400, 5 * width / max(gap, 1e-12))))
    tmax = max(20000, 3 * window)
    if name in ('H10_R2.00', 'H10_R2.50', 'H10_R3.00'):
        out['tpm_search'] = 'archived cutoffs checked'
        Hc = H.tocsc()
        for lab, k in [('e1', old['cost_tpm_e1']), ('relE', rel['cost_tpm_relE'])]:
            r = solvers.tpm_run(Hc, None, ref, int(k), Emax, E0, targets[lab], tmax=tmax, window=window)
            assert r['success'], (name, lab)
            out['cost_tpm_' + lab] = int(k)
        out['cost_tpm_gap4'] = int(old['cost_tpm_gap4'])
    else:
        out['tpm_search'] = 'repeated'
        eps = sorted(set(old['eps_list'].values()) | set(targets.values()))
        cost, runs = solvers.tpm_cost(H, ref, E0, Emax, eps, tmax=tmax, window=window, with_diag=False)
        for lab, e in targets.items():
            v = cost[e]['k_iter']
            out['cost_tpm_' + lab] = int(v) if np.isfinite(v) and (lab != 'gap4' or gap > 1e-9) else None
        out['tpm_runs'] = {str(k): [v['err_iter'], v['t']] for k, v in sorted(runs.items())}
    if name.startswith('N2'):
        prob = solvers.DMRGProblem(c, '/tmp/dmrg_cost/' + name, n_threads=1)
        rec = solvers.dmrg_cost(prob, E0, [min(EPS, eps_rel)])[1]
        out['dmrg_rec'] = rec.tolist()
        out['cost_dmrg_e1'], out['cost_dmrg_relE'] = first(rec, EPS), first(rec, eps_rel)
    else:
        out['cost_dmrg_e1'], out['cost_dmrg_relE'] = old['cost_dmrg_e1'], rel['cost_dmrg_relE']
    clean = lambda v: v.item() if isinstance(v, np.generic) else v
    Path('data/canonical').mkdir(exist_ok=True)
    Path('data/canonical/' + name + '.json').write_text(json.dumps({k: clean(v) for k, v in out.items()}))
    print(name, *['%s %s (%s)' % (k, out[k], o) for k, o in [('cost_tpm_e1', old['cost_tpm_e1']), ('cost_sci_e1', old['cost_sci_e1']),
          ('cost_dmrg_e1', old['cost_dmrg_e1']), ('cost_tpm_relE', rel['cost_tpm_relE']), ('cost_sci_relE', rel['cost_sci_relE']),
          ('cost_dmrg_relE', rel['cost_dmrg_relE']), ('s_tpm', old['s_tpm']), ('s_tpm_relE', rel['s_tpm_relE']), ('s_skqd', old['s_skqd'])]],
          round(time.time() - t), flush=True)


if __name__ == '__main__':
    for name in sys.argv[1:] or sorted(p.stem for p in Path('data/integrals').glob('*.npz')):
        run(name)
