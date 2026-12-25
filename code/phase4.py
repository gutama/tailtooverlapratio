"""Phase 4: cheap estimates of the predictors from states that do not need the exact ground state.
  * DMRG at low bond dimension (D = 4, 8, 16): amplitudes from the MPS
  * CASSCF (molecules): leading-determinant weight and tail of the CAS vector
  * pilot SCI: the variational state of a small SCI run (1/10 of the size SCI needed at 10x eps)
"""
import os, json, time
import numpy as np
import systems, solvers, predictors as P, phase1
import os as _os_root
ROOT = _os_root.environ.get("TTO_ROOT", _os_root.path.dirname(_os_root.path.dirname(_os_root.path.abspath(__file__))))

KS = [10, 100, 1000]


def mps_to_vector(pm, n):
    arrs = [np.asarray(t.blocks[0].reduced) for t in pm.tensors]
    v = arrs[0]
    if v.ndim == 2:
        v = v[None]
    for j, a in enumerate(arrs[1:]):
        if a.ndim == 2:
            a = a[:, :, None]
        v = np.tensordot(v, a, axes=([v.ndim - 1], [0]))
    v = v.reshape(-1)
    idx = np.arange(2 ** n)
    rev = np.zeros_like(idx)
    for q in range(n):
        rev |= ((idx >> (n - 1 - q)) & 1) << q
    out = np.zeros(2 ** n)
    out[rev] = v
    return out


def dmrg_state_amplitudes(c, prob, D):
    """Returns (amplitude magnitudes, amplitude of the reference configuration, energy)."""
    d = prob.d
    ket = d.get_random_mps(tag=f"C{D}", bond_dim=D, nroots=1)
    E = d.dmrg(prob.mpo, ket, n_sweeps=12, bond_dims=[D] * 12, noises=[1e-4] * 4 + [1e-5] * 4 + [0],
               thrds=[1e-10] * 12, iprint=0)
    if c["group"] == "molecule":
        dets, vals = d.get_csf_coefficients(ket, cutoff=1e-7, iprint=0)
        dets = np.asarray(dets)
        vals = np.asarray(vals, float)
        na = c["nelec"][0]
        order = np.asarray(prob.order)
        hf = np.array([3 if order[p] < na else 0 for p in range(len(order))])
        hit = np.all(dets == hf[None, :], axis=1)
        a_ref = float(vals[hit][0]) if hit.any() else 0.0
        return np.abs(vals), a_ref, float(E)
    from pyblock2.algebra.io import MPSTools
    ket = d.adjust_mps(ket, dot=1)[0]
    pm = MPSTools.from_block2(ket)
    if c["group"] == "control":  # DMRG lives on the history block (selector = 0)
        v = mps_to_vector(pm, c["n"] - 1)
        full = np.zeros(2 ** c["n"])
        full[0::2] = v  # selector is the lowest bit, fixed to 0
        v = full
    else:
        v = mps_to_vector(pm, c["n"])
    v = v[c["basis"]]
    v /= np.linalg.norm(v)
    return np.abs(v), float(v[c["ref"]]), float(E)


def features_from_amplitudes(a, a_ref, dim, eps_rel):
    a = np.sort(np.abs(a))[::-1]
    p = a ** 2 / np.sum(a ** 2)
    tail = np.concatenate([[1.0], np.clip(1 - np.cumsum(p), 0, 1)])
    out = dict(d2_ref=a_ref ** 2 / np.sum(a ** 2))
    for k in KS:
        out[f"tau2_k{k}"] = tail[min(k, len(tail) - 1)] if k <= dim else np.nan
        out[f"ratio_ref_k{k}"] = out[f"tau2_k{k}"] / out["d2_ref"] if out["d2_ref"] > 0 else np.inf
    out["s_skqd"] = P.min_s(tail, eps_rel / 4)
    out["s_tpm"] = P.min_s(tail, out["d2_ref"] * eps_rel)
    # a cheap state captures only part of the true tail: below its own resolution it reports 0,
    # so also keep how many amplitudes it resolved
    out["n_amp"] = int(np.count_nonzero(a))
    out["tau2_f0.01"] = tail[min(max(1, int(round(0.01 * dim))), len(tail) - 1)]
    return out


def run_case(case, row, threads=2, log=print):
    c = systems.build(case)
    eps_rel = row["eps_rel"]
    dim = c["H"].shape[0]
    res = dict(name=c["name"])
    if c["group"] == "molecule":
        c["order"] = phase1.molecule_order(c)
    prob = solvers.DMRGProblem(c, f"/tmp/b2p4/{c['name']}", n_threads=threads)
    for D in (4, 8, 16):
        t = time.time()
        a, a_ref, E = dmrg_state_amplitudes(c, prob, D)
        f = features_from_amplitudes(a, a_ref, dim, eps_rel)
        res.update({f"dmrg{D}_{k}": v for k, v in f.items()})
        res[f"dmrg{D}_E_err"] = E - row["E0"]
        res[f"dmrg{D}_t"] = time.time() - t
    # pilot SCI: run the same CIPSI growth, stop at the size that SCI needed for 10x eps / 10
    budget = row.get("cost_sci_e10")
    budget = max(10, int(budget / 10)) if budget is not None and np.isfinite(budget) else 100
    H = c["H"]
    S = np.array([c["ref"]])
    Hc = H.tocsc()
    diag = H.diagonal()
    while True:
        E, v = solvers.subspace_ground(H, S)
        if len(S) >= budget or len(S) >= dim:
            break
        r = Hc[:, S] @ v
        r[S] = 0
        den = E - diag
        den[S] = -1
        imp = r ** 2 / np.maximum(np.abs(den), 1e-12)
        nz = np.count_nonzero(imp)
        if nz == 0:
            break
        nadd = min(nz, max(1, int(np.ceil(0.25 * len(S)))), budget - len(S))
        S = np.concatenate([S, np.argpartition(-imp, nadd - 1)[:nadd]])
    ref_amp = v[np.nonzero(S == c["ref"])[0][0]]
    f = features_from_amplitudes(v, ref_amp, dim, eps_rel)
    res.update({f"sci_{k}": val for k, val in f.items()})
    res["sci_budget"] = len(S)
    res["sci_E_err"] = E - row["E0"]
    if c["group"] == "molecule":
        from pyscf import mcscf
        from systems import CAS_SPEC
        ncas, nelcas = CAS_SPEC.get(c["kind"], (4, 4))
        mc = mcscf.CASSCF(c["mf"], ncas, nelcas)
        if c["nfrozen"]:
            mc.frozen = c["nfrozen"]
        mc.verbose = 0
        mc.kernel()
        ci = np.asarray(mc.ci).ravel()
        f = features_from_amplitudes(ci, np.max(np.abs(ci)), dim, eps_rel)
        res.update({f"cas_{k}": val for k, val in f.items()})
    log(f"{c['name']}: dmrg8 d2={res['dmrg8_d2_ref']:.3f} (exact {row['d2_ref']:.3f}) "
        f"tau2_k100={res.get('dmrg8_tau2_k100', np.nan):.2e} (exact {row.get('tau2_k100', np.nan)})")
    return res


def main(names=None, threads=1, log=print, wait_for_all=False):
    import glob
    from run_all import _clean
    RES = ROOT + "/results"
    OUT = os.environ.get("P4OUT", "phase4")
    os.makedirs(f"{RES}/{OUT}", exist_ok=True)
    cases = {c["name"]: c for c in systems.case_list()}
    done_any = True
    while done_any:
        done_any = False
        for f in sorted(glob.glob(f"{RES}/cases/*.json")):
            nm = os.path.basename(f)[:-5]
            if names is not None and nm not in names:
                continue
            out = f"{RES}/{OUT}/{nm}.json"
            if os.path.exists(out):
                continue
            row = json.load(open(f))
            try:
                res = run_case(cases[nm], row, threads=threads, log=log)
                json.dump(_clean(res), open(out, "w"))
                done_any = True
            except Exception:
                import traceback
                log(f"FAILED {nm}\n{traceback.format_exc()}")
        if wait_for_all and len(glob.glob(f"{RES}/{OUT}/*.json")) < len(cases):
            done_any = True
            time.sleep(30)
