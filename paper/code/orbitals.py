"""Refresh data/orbitals.csv for the fixed canonical basis.
Canonical rows come from data/canonical. The N2 rows in CISD natural and Boys orbitals are
recomputed from the same canonical orbitals, with degenerate natural orbitals aligned by the
same rule. Other rows keep their archived values. Uses ../code/solvers.py.
"""
import json, sys
import numpy as np
import pandas as pd
from pathlib import Path
from molecules import molecule_case, det_hamiltonian, align_degenerate
sys.path.append('../code')
import solvers
from classical import spectrum, features, EPS


def fill(t, i, traj, E0, sci, tpm, new):
    for cap in (1, 4, 9, 16, 32, 64):
        k, err = [x for x in traj if x[0] <= cap][-1]
        t.loc[i, 'k%d' % cap], t.loc[i, 'E%d' % cap] = int(k), E0 + err
    t.loc[i, 'SCI'], t.loc[i, 'TPM'] = sci, np.nan if tpm is None else tpm
    for k, v in new.items():
        t.loc[i, k] = v


def cisd_density(mf, nf):
    """One-particle density of the lowest CISD root from dense diagonalization. The default
    iterative solver can land on different roots for stretched N2."""
    from pyscf import ci
    s = ci.CISD(mf, frozen=nf)
    eris = s.ao2mo()
    no, nv = s.nocc, s.nmo - s.nocc
    head = 1 + no * nv

    def sym(v):
        c2 = v[head:].reshape(no, no, nv, nv)
        return np.r_[v[:head], (.5 * (c2 + c2.transpose(1, 0, 3, 2))).ravel()]
    n = head + (no * nv) ** 2
    M = np.column_stack([sym(s.contract(sym(e), eris)) for e in np.eye(n)])
    w, V = np.linalg.eig(M)
    assert abs(w.imag).max() < 1e-8
    order = np.argsort(w.real)
    assert w.real[order[1]] - w.real[order[0]] > 1e-6
    v = sym(V[:, order[0]].real)
    v /= np.sqrt(ci.cisd.dot(v, v, s.nmo, s.nocc))
    return s.make_rdm1(v)[nf:, nf:]


def rotated(R, orb):
    from pyscf import lo, mcscf, ao2mo
    c = molecule_case('N2', R, build_matrix=False)
    mf, nf, n = c['mf'], c['nfrozen'], c['norb']
    C = mf.mo_coeff.copy()
    if orb == 'cisdno':
        occ, U = np.linalg.eigh(cisd_density(mf, nf))
        o = np.argsort(-occ)
        act = align_degenerate(c['mol'], C[:, nf:] @ U[:, o], occ[o])
    else:
        act = lo.Boys(c['mol'], C[:, nf:]).kernel()
    C = np.hstack([C[:, :nf], act])
    cas = mcscf.CASCI(mf, n, c['nelec'])
    h1, ecore = cas.get_h1eff(C)
    return det_hamiltonian(h1, ao2mo.restore(1, cas.get_h2eff(C), n), n, c['nelec'], ecore)


if __name__ == '__main__':
    t = pd.read_csv('data/orbitals.csv')
    num = [c for c in t.columns if c not in ('name', 'orb', 'family')]
    t[num] = t[num].astype(float)
    for i, r in t.iterrows():
        if r.orb == 'canonical':
            d = json.loads(Path('data/canonical/' + r['name'] + '.json').read_text())
            # The C2 ground states at 1.6 and 2 A are orthogonal to RHF, so their cutoffs follow rounding.
            if r['name'] not in ('C2_R1.60', 'C2_R2.00') and not r['name'].startswith('N2'):
                assert d['cost_sci_e1'] == r.SCI and d['cost_tpm_e1'] == r.TPM, r['name']
                continue
            fill(t, i, d['sci_traj'], d['E0'], d['cost_sci_e1'], d['cost_tpm_e1'],
                 {} if r['name'][0] == 'C' else dict(E0=d['E0'], Eref=d['E_ref'], delta2=d['d2_ref'], Lambda=d['Lambda'], s_tpm=d['s_tpm'], s_skqd=d['s_skqd']))
        elif r['name'].startswith('N2'):
            H = rotated(float(r['name'].split('_R')[1]), r.orb)
            ref = int(np.argmin(H.diagonal()))
            E0, E1, top, psi = spectrum(H)
            assert abs(E0 - r.E0) < 1e-8
            traj = solvers.sci_cost(H, ref, E0, [EPS])[1]
            window = int(min(20000, max(400, 5 * (top - E0) / (E1 - E0))))
            tpm = solvers.tpm_cost(H, ref, E0, top, [EPS], tmax=max(20000, 3 * window), window=window, with_diag=False)[0][EPS]['k_iter']
            sci = next(int(k) for k, e in traj if e <= EPS)
            print(r['name'], r.orb, 'SCI', sci, r.SCI, 'TPM', tpm, r.TPM, flush=True)
            fill(t, i, traj, E0, sci, tpm, dict(E0=E0, Eref=H[ref, ref], delta2=psi[ref] ** 2, Lambda=top - E0, **features(psi, ref, EPS, top - E0)))
    for c in ('dim', 's_tpm', 's_skqd', 'SCI') + tuple('k%d' % k for k in (1, 4, 9, 16, 32, 64)):
        t[c] = t[c].astype(int)
    t.to_csv('data/orbitals.csv', index=False)
