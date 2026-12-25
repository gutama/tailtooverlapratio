"""Classical solvers whose resource needs define 'cost':
  * TPM  : truncated power method (paper Eq. 3.1), cost = cutoff k (configurations kept)
  * SCI  : CIPSI-type selected CI on the same configuration basis, cost = determinants
  * DMRG : block2, cost = MPS bond dimension
Cost = smallest resource reaching E - E0 <= eps.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import scipy.linalg as sla


def subspace_ground(H, idx, v0=None):
    idx = np.asarray(idx)
    Hs = H[idx][:, idx]
    n = len(idx)
    if n <= 2500:
        w, V = sla.eigh(Hs.toarray(), subset_by_index=[0, 0])
        return w[0], V[:, 0]
    w, V = eigsh(Hs, k=1, which="SA", v0=v0, tol=1e-10)
    return w[0], V[:, 0]


# --------------------------------------------------------------------------------------
# Truncated power method
# --------------------------------------------------------------------------------------

def tpm_run(Hc, Hdiag_unused, ref, k, c, E0, eps, tmax=20000, window=400, phi0=None):
    # window: iterations without eps/50 improvement before declaring the run stalled
    """Run TPM phi_{t+1} = P_k(A phi_t)/||.||, A = c I - H, from the reference configuration
    (or a supplied sparse start phi0 = (idx, vals)).  Hc: CSC matrix.
    Returns dict with min iterate energy, iterations, final support, and the energy after
    diagonalising H on the final support."""
    dim = Hc.shape[0]
    if phi0 is None:
        idx = np.array([ref])
        val = np.array([1.0])
    else:
        idx, val = phi0
    best = np.inf
    hist = []
    t_success = None
    for t in range(1, tmax + 1):
        y = -(Hc[:, idx] @ val)  # -H phi (dense)
        y[idx] += c * val
        E = c - val @ y[idx]  # <phi|H|phi> of current iterate
        hist.append(E)
        if E < best:
            best = E
        if best - E0 <= eps:
            t_success = t
            break
        if t > window and (hist[-window] - best) < eps / 50:
            break
        if k >= dim:
            nz = np.nonzero(y)[0]
        else:
            nzc = np.count_nonzero(y)
            if nzc <= k:
                nz = np.nonzero(y)[0]
            else:
                nz = np.argpartition(-np.abs(y), k - 1)[:k]
        val = y[nz]
        val = val / np.linalg.norm(val)
        idx = nz
    return dict(best=best, t=t, success=t_success is not None, idx=idx, val=val)


def tpm_cost(H, ref, E0, Emax, eps_list, kgrid=None, tmax=20000, with_diag=True, log=None,
             window=400):
    """For each eps: smallest k on a sqrt(2) grid for which TPM reaches eps (iterate energy),
    and the smallest k for which diagonalising on the TPM support reaches eps.  All runs use
    the strictest eps for their stopping rule, so they serve every eps in the list."""
    eps_list = sorted(eps_list)
    eps = eps_list[0]
    dim = H.shape[0]
    Hc = H.tocsc()
    c = Emax
    if kgrid is None:
        kgrid = sorted(set([int(round(2 ** (j / 2))) for j in range(0, 2 * int(np.log2(dim)) + 3)]
                           + [dim]))
        kgrid = [k for k in kgrid if k <= dim]
    res = {}

    def run(k):
        if k not in res:
            r = tpm_run(Hc, None, ref, k, c, E0, eps, tmax=tmax, window=window)
            Ed = np.nan
            if with_diag:
                Ed = r["best"] if r["success"] else subspace_ground(H, r["idx"])[0]
            res[k] = dict(err_iter=r["best"] - E0, err_diag=Ed - E0, t=r["t"], ok=r["success"])
            if log:
                log(f"   TPM k={k} err_iter={r['best'] - E0:.3e} err_diag={Ed - E0:.3e} t={r['t']}")
        return res[k]

    def bisect(key, e):
        lo = -1
        # exponential search from the bottom keeps the cheap runs first
        j = 0
        while j < len(kgrid) and run(kgrid[j])[key] > e:
            lo = j
            j = 2 * j + 1 if j > 0 else 1
        if j >= len(kgrid):
            j = len(kgrid) - 1
            if run(kgrid[j])[key] > e:
                return np.inf
        hi = j
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if run(kgrid[mid])[key] <= e:
                hi = mid
            else:
                lo = mid
        return kgrid[hi]

    out = {}
    for e in eps_list:
        out[e] = dict(k_iter=bisect("err_iter", e),
                      k_diag=bisect("err_diag", e) if with_diag else np.nan)
    return out, res


# --------------------------------------------------------------------------------------
# CIPSI-type selected CI
# --------------------------------------------------------------------------------------

def sci_cost(H, ref, E0, eps_list, growth=0.25, max_dim=None, log=None):
    """Grow a variational space from the reference configuration by adding the configurations
    with the largest second-order energy contributions |<x|H|psi_S>|^2/(E - H_xx), ~25% per step.
    Returns, for each eps, the smallest space size whose variational energy is within eps,
    plus the whole (size, error) trajectory."""
    dim = H.shape[0]
    Hc = H.tocsc()
    diag = H.diagonal()
    S = np.array([ref])
    traj = []
    v = None
    eps_min = min(eps_list)
    while True:
        E, c = subspace_ground(H, S)
        traj.append((len(S), E - E0))
        if log:
            log(f"   SCI n={len(S)} err={E - E0:.3e}")
        if E - E0 <= eps_min * 0.5 or len(S) >= dim:
            break
        r = Hc[:, S] @ c
        r[S] = 0.0
        denom = E - diag
        denom[S] = -1.0
        imp = r ** 2 / np.maximum(np.abs(denom), 1e-12)
        nz = np.count_nonzero(imp)
        if nz == 0:
            break
        nadd = min(nz, max(1, int(np.ceil(growth * len(S)))))
        new = np.argpartition(-imp, nadd - 1)[:nadd]
        S = np.concatenate([S, new])
    traj = np.array(traj)
    out = {}
    for e in eps_list:
        ok = np.nonzero(traj[:, 1] <= e)[0]
        out[e] = traj[ok[0], 0] if len(ok) else np.inf
    return out, traj


# --------------------------------------------------------------------------------------
# DMRG (block2)
# --------------------------------------------------------------------------------------

_E = {(0, 0): [("I", 1.0), ("N", -1.0)], (1, 1): [("N", 1.0)],
      (0, 1): [("X", 0.5), ("Y", -0.5)], (1, 0): [("X", 0.5), ("Y", 0.5)]}


def qubit_terms_to_strings(terms):
    """Local real operators -> dict {(ops, sites): coef} with block2 Pauli-mode site operators
    I, N, X, Y (real Y = [[0,-1],[1,0]])."""
    acc = {}
    for O, qs in terms:
        O = np.asarray(O, float)
        m = len(qs)
        for l in range(O.shape[1]):
            for lp in np.nonzero(O[:, l])[0]:
                prods = [("", (), O[lp, l])]
                for j, q in enumerate(qs):
                    a, b = (lp >> j) & 1, (l >> j) & 1
                    new = []
                    for s, st, cf in prods:
                        for ch, cc in _E[a, b]:
                            if ch == "I":
                                new.append((s, st, cf * cc))
                            else:
                                new.append((s + ch, st + (q,), cf * cc))
                    prods = new
                for s, st, cf in prods:
                    order = np.argsort(st)
                    key = ("".join(s[i] for i in order), tuple(st[i] for i in order))
                    acc[key] = acc.get(key, 0.0) + cf
    return {k: v for k, v in acc.items() if abs(v) > 1e-14}


class DMRGProblem:
    def __init__(self, case, scratch, n_threads=4):
        from pyblock2.driver.core import DMRGDriver, SymmetryTypes
        import os
        os.makedirs(scratch, exist_ok=True)
        self.case = case
        if case["group"] == "molecule":
            d = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SZ, n_threads=n_threads,
                           stack_mem=int(2e9))
            norb = case["norb"]
            na, nb = case["nelec"]
            d.initialize_system(n_sites=norb, n_elec=na + nb, spin=na - nb)
            h1, eri = case["h1"], case["eri"]
            order = case.get("order")
            if order is None:
                order = d.orbital_reordering(h1, eri)
            order = np.asarray(order)
            self.order = order
            h1o = h1[order][:, order]
            erio = eri[order][:, order][:, :, order][:, :, :, order]
            self.mpo = d.get_qc_mpo(h1e=h1o, g2e=erio, ecore=case["ecore"], iprint=0)
        else:
            d = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SGB, n_threads=n_threads,
                           stack_mem=int(2e9))
            if case["group"] == "control":
                n, terms = case["n"] - 1, case["block_terms"]
            else:
                n, terms = case["n"], case["terms"]
            d.initialize_system(n_sites=n, pauli_mode=True)
            strings = qubit_terms_to_strings(terms)
            b = d.expr_builder()
            const = 0.0
            for (ops, st), cf in strings.items():
                if ops == "":
                    const += cf
                else:
                    b.add_term(ops, list(st), cf)
            if const:
                b.add_const(const)
            self.mpo = d.get_mpo(b.finalize(adjust_order=True), iprint=0)
            self.order = np.arange(n)
        self.d = d

    def energy(self, D, n_sweeps=20, seed=1234):
        d = self.d
        ket = d.get_random_mps(tag=f"K{D}", bond_dim=D, nroots=1)
        nz = n_sweeps
        noises = [1e-4] * 4 + [1e-5] * 4 + [0.0]
        E = d.dmrg(self.mpo, ket, n_sweeps=nz, bond_dims=[D] * nz, noises=noises,
                   thrds=[1e-10] * nz, iprint=0, tol=1e-10)
        return float(E)


def dmrg_cost(prob, E0, eps_list, Dgrid=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512),
              log=None):
    """Energies at increasing bond dimension until the smallest eps is met (two repeats with
    different random starts at each D, keep the lower)."""
    rec = []
    eps_min = min(eps_list)
    for D in Dgrid:
        E = min(prob.energy(D), prob.energy(D))
        rec.append((D, E - E0))
        if log:
            log(f"   DMRG D={D} err={E - E0:.3e}")
        if E - E0 <= eps_min:
            break
    rec = np.array(rec)
    out = {}
    for e in eps_list:
        ok = np.nonzero(rec[:, 1] <= e)[0]
        out[e] = rec[ok[0], 0] if len(ok) else np.inf
    return out, rec
