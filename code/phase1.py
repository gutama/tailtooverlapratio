"""Phase 1: exact ground state + candidate predictors for one case."""
import os, time
import numpy as np
import systems, predictors as P

KS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
EPS_BASE = 1.6e-3


def qubit_vector(c, psi):
    n = c["n"]
    if c["group"] == "molecule":
        civec = psi.reshape(len(psi) // int(round(np.sqrt(len(psi)))), -1) if False else None
        from pyscf.fci import cistring
        na = cistring.num_strings(c["norb"], c["nelec"][0])
        nb = cistring.num_strings(c["norb"], c["nelec"][1])
        return P.molecule_qubit_vector(psi.reshape(na, nb), c["norb"], c["nelec"], c["order"])
    v = np.zeros(2 ** n)
    v[c["basis"]] = psi
    return v


def molecule_order(c):
    """Fiedler orbital ordering from block2 (same ordering used later by DMRG)."""
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes
    d = DMRGDriver(scratch="/tmp/b2_order", symm_type=SymmetryTypes.SZ, n_threads=1)
    d.initialize_system(n_sites=c["norb"], n_elec=sum(c["nelec"]), spin=0)
    return np.asarray(d.orbital_reordering(c["h1"], c["eri"]))


def compute(case, cache_dir, log=print):
    t0 = time.time()
    c = systems.build(case)
    H = c["H"]
    dim = H.shape[0]
    w, V, emax = P.exact_spectrum(H, nroots=3)
    E0, E1 = w[0], w[1]
    psi = V[:, 0]
    if psi[np.argmax(np.abs(psi))] < 0:
        psi = -psi
    gap = E1 - E0
    Lam = emax - E0
    gamma = gap / Lam
    tail, l1 = P.tail_curve(psi)
    ref = c["ref"]
    d2_ref = psi[ref] ** 2
    fidx, fval = P.fois_state(H, ref)
    d2_fois = float((psi[fidx] @ fval) ** 2)
    e_fois = float(fval @ (H[fidx][:, fidx] @ fval))
    row = dict(name=c["name"], family=c["family"], group=c["group"], size=c["size"],
               n_qubits=c["n"], dim=dim, E0=E0, E1=E1, Emax=emax, gap=gap, Lambda=Lam,
               gamma=gamma, E_ref=float(H[ref, ref]), d2_ref=d2_ref, d2_fois=d2_fois,
               E_fois=e_fois, n_fois=len(fidx), top_is_ref=int(np.argmax(np.abs(psi)) == ref),
               l1=float(np.abs(psi).sum()), ipr=float(np.sum(psi ** 4)))
    if c["group"] == "molecule":
        row["R"] = c["R"]
        row["E_hf"] = c["e_hf"]
        d2c, ecas, efci2, info = P.casscf_overlap(c)
        row.update(d2_cas=d2c, E_cas=ecas, E0_check_casbasis=efci2, ncas=info["ncas"])
        c["order"] = molecule_order(c)
    else:
        row["d2_cas"] = np.nan
    # guide overlap used for the "multi-reference" column: CASSCF for molecules, FOIS otherwise
    row["d2_mr"] = row["d2_cas"] if c["group"] == "molecule" else d2_fois
    for k in KS:
        if k <= dim:
            row[f"tau2_k{k}"] = tail[k]
            row[f"ratio_ref_k{k}"] = tail[k] / d2_ref
            row[f"ratio_mr_k{k}"] = tail[k] / row["d2_mr"]
    for frac in (0.001, 0.01, 0.1):
        k = max(1, int(round(frac * dim)))
        row[f"tau2_f{frac}"] = tail[k]
    # accuracy target: 1.6e-3 in native units (Hartree, J); factoring-style controls use the
    # paper's own decision accuracy (b - a)/4 = gap/4, since their spectra are normalised
    eps_abs = gap / 4 if c["group"] == "control" else EPS_BASE * c["eps_unit"]
    row["eps_abs"] = eps_abs
    eps_rel = eps_abs / Lam
    row["eps_rel"] = eps_rel
    row["s_skqd"] = P.min_s(tail, eps_rel / 4)
    row["s_tpm"] = P.min_s(tail, d2_ref * eps_rel)
    row["s_tpmgap"] = P.min_s(tail, gamma ** 2 * min(d2_ref, eps_rel))
    k7, k8 = P.k_from_bound(tail, l1, np.sqrt(d2_ref), gamma, eps_rel, dim)
    row["k_thm7"], row["k_thm8"] = k7, k8
    # ratio at the SKQD support size: does tau^2/delta^2 stay O(1) where SKQD is happy?
    s = max(1, row["s_skqd"])
    row["ratio_at_skqd"] = tail[s] / d2_ref
    # entanglement and magic
    v = qubit_vector(c, psi)
    n = c["n"]
    row["S_half"] = P.half_entropy(v, n)
    m2, m2se = P.stabilizer_renyi2(v, n, n_samples=300 if n > 16 else 400)
    row["M2"], row["M2_se"] = m2, m2se
    row["t_phase1"] = time.time() - t0
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(os.path.join(cache_dir, f"{c['name']}.npz"), psi=psi, tail=tail, l1=l1,
                        evals=w, order=c.get("order", np.arange(n)))
    log(f"{c['name']}: dim={dim} E0={E0:.6f} gap={gap:.3e} d2_ref={d2_ref:.3f} "
        f"tau2_k10={tail[min(10, dim)]:.2e} S={row['S_half']:.2f} M2={m2:.2f} t={row['t_phase1']:.0f}s")
    return row, c, psi
