"""Pre-submission tests:
  (1) simulated SKQD / ideal-SQD sample cost on every benchmark case,
  (2) molecular cases in other orbital bases (CISD natural orbitals, Boys-localized orbitals),
  (3) a relative accuracy target: 1% of the reference-state correlation energy E_ref - E0.
One JSON per case and test in results/extra/<test>/.  Usage from a cell:
    extra_tests.run_skqd_rel(names);  extra_tests.run_orbitals(names, orbs=("mp2no", "boys"))
"""
import os, json, time, traceback
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
import systems, solvers, predictors as P
from run_all import _clean
import os as _os_root
ROOT = _os_root.environ.get("TTO_ROOT", _os_root.path.dirname(_os_root.path.dirname(_os_root.path.abspath(__file__))))

OUT = ROOT + "/results/extra"
CASES = ROOT + "/results/cases"
CACHE = os.environ.get("TTO_CACHE", os.path.join(ROOT, ".cache", "psi"))
EPS = 1.6e-3
REL = 0.01
K_KRYLOV = 10


def _save(sub, name, row):
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)
    with open(f"{OUT}/{sub}/{name}.json", "w") as f:
        json.dump(_clean(row), f)


def _done(sub, name):
    return os.path.exists(f"{OUT}/{sub}/{name}.json")


def ground_state(c):
    os.makedirs(CACHE, exist_ok=True)
    fn = f"{CACHE}/{c['name']}_gs.npz"
    if os.path.exists(fn):
        z = np.load(fn)
        return float(z["E0"]), float(z["E1"]), float(z["emax"]), z["psi"]
    w, V, emax = P.exact_spectrum(c["H"], nroots=3)
    psi = V[:, 0]
    if psi[np.argmax(np.abs(psi))] < 0:
        psi = -psi
    np.savez(fn, E0=w[0], E1=w[1], emax=emax, psi=psi)
    return float(w[0]), float(w[1]), float(emax), psi


def supports(psi, ref, eps, Lam):
    tail, l1 = P.tail_curve(psi)
    d2 = float(psi[ref] ** 2)
    er = eps / Lam
    return dict(s_tpm=P.min_s(tail, d2 * er), s_skqd=P.min_s(tail, er / 4), d2_ref=d2,
                tau2_k100=float(tail[min(100, len(tail) - 1)]),
                ratio_k100=float(tail[min(100, len(tail) - 1)] / max(d2, 1e-300)),
                l1sq=float(np.abs(psi).sum() ** 2))


# --------------------------------------------------------------------------------------
# (1) sample cost of SKQD (Krylov states from the reference) and of ideal ground-state sampling
# --------------------------------------------------------------------------------------

def _cdfs(H, ref, Lam, E0, Emax, K):
    dim = H.shape[0]
    mid = 0.5 * (E0 + Emax)
    Hs = (H - mid * sp.identity(dim, format="csr")).tocsr()
    dt = np.pi / Lam
    phi = np.zeros(dim, dtype=complex)
    phi[ref] = 1.0
    cdfs = []
    for j in range(K):
        if j > 0:
            phi = expm_multiply(-1j * dt * Hs, phi)
        p = np.abs(phi) ** 2
        c = np.cumsum(p)
        cdfs.append(c / c[-1])
    return cdfs


def sample_cost(H, cdfs, E0, eps_list, seeds=3, mmin=4, mmax=22):
    """Total shots N (powers of 2) after which diagonalising H on the sampled configurations
    reaches each eps; shots are split evenly over the distributions in cdfs.  Returns, per eps,
    the median over seeds of (shots, subspace size); inf where 2^mmax shots do not suffice."""
    dim = H.shape[0]
    K = len(cdfs)
    emin = min(eps_list)
    per_seed = []
    traj_all = []
    for seed in range(seeds):
        rng = np.random.default_rng(1000 + seed)
        mask = np.zeros(dim, bool)
        total = 0
        nsub_last = -1
        err = np.inf
        traj = []
        for m in range(mmin, mmax + 1):
            N = 2 ** m
            add = N - total
            q, r = divmod(add, K)
            cursor = total % K
            for j, c in enumerate(cdfs):
                each = q + int((j - cursor) % K < r)
                x = np.searchsorted(c, rng.random(each), side="right")
                mask[np.minimum(x, dim - 1)] = True
                total += each
            assert total == N
            idx = np.nonzero(mask)[0]
            if len(idx) != nsub_last:
                err = solvers.subspace_ground(H, idx)[0] - E0
                nsub_last = len(idx)
            traj.append((N, len(idx), err))
            if err <= emin or len(idx) == dim:
                break
        per_seed.append(traj)
        traj_all.append(traj)
    out = {}
    for e in eps_list:
        Ns, Ss = [], []
        for traj in per_seed:
            hit = [(N, s) for (N, s, er) in traj if er <= e]
            Ns.append(hit[0][0] if hit else np.inf)
            Ss.append(hit[0][1] if hit else np.inf)
        out[e] = dict(shots=float(np.median(Ns)), nsub=float(np.median(Ss)))
    return out, traj_all


# --------------------------------------------------------------------------------------
# (3) relative target: costs from saved run records where they decide it, else rerun
# --------------------------------------------------------------------------------------

def _first_below(rec, e):
    for x, err in rec:
        if err is not None and err <= e:
            return x
    return None


def tpm_from_runs(runs, e):
    ks = sorted((int(k), v) for k, v in runs.items())
    ok = [k for k, v in ks if v["err_iter"] is not None and v["err_iter"] <= e]
    if not ok:
        return None, None
    hi = min(ok)
    fails = [k for k, v in ks if k < hi and (v["err_iter"] is None or v["err_iter"] > e)]
    lo = max(fails) if fails else 0
    return hi, lo


def run_skqd_rel(names, log=print, seeds=3):
    for c0 in systems.case_list():
        if c0["name"] not in names or _done("skqd_rel", c0["name"]):
            continue
        t0 = time.time()
        try:
            row0 = json.load(open(f"{CASES}/{c0['name']}.json"))
            c = systems.build(c0)
            H = c["H"]
            E0, E1, emax, psi = ground_state(c)
            assert abs(E0 - row0["E0"]) < 1e-6, (E0, row0["E0"])
            Lam = emax - E0
            gap = E1 - E0
            ref = c["ref"]
            eps = row0["eps_abs"]
            row = dict(name=c["name"], family=c["family"], group=c["group"], dim=H.shape[0],
                       n_qubits=c["n"], E0=E0, E_ref=float(H[ref, ref]), Lambda=Lam, gap=gap, eps=eps)
            eps_list = [eps]
            if c["group"] != "control":
                eps_r = REL * (row["E_ref"] - E0)
                row["eps_relE"] = eps_r
                eps_list.append(eps_r)
                row.update({f"{k}_relE": v for k, v in supports(psi, ref, eps_r, Lam).items()})
                # classical costs at the relative target
                eps_min_run = min(row0["eps_list"].values())
                sci = _first_below(row0["sci_traj"], eps_r)
                if sci is None:
                    sc, _ = solvers.sci_cost(H, ref, E0, [eps_r])
                    sci = sc[eps_r]
                    row["sci_relE_rerun"] = 1
                row["cost_sci_relE"] = sci
                dm = _first_below(row0["dmrg_rec"], eps_r)
                row["cost_dmrg_relE"] = dm if dm is not None else np.nan  # nan: needs a tighter run
                hi, lo = tpm_from_runs(row0["tpm_runs"], eps_r) if eps_r >= eps_min_run else (None, None)
                if hi is not None and (lo == 0 or hi / max(lo, 1) <= 1.5):
                    row["cost_tpm_relE"] = hi
                else:
                    window = int(min(20000, max(400, 5 * Lam / max(gap, 1e-12))))
                    dim = H.shape[0]
                    kg = sorted(set([int(round(2 ** (j / 2))) for j in range(0, 2 * int(np.log2(dim)) + 3)] + [dim]))
                    kg = [k for k in kg if k <= dim and (lo is None or k > lo) and (hi is None or k <= hi)]
                    tp, runs = solvers.tpm_cost(H, ref, E0, emax, [eps_r], kgrid=kg,
                                                tmax=max(20000, 3 * window), window=window, with_diag=False)
                    row["cost_tpm_relE"] = tp[eps_r]["k_iter"]
                    row["tpm_relE_rerun"] = 1
            # SKQD and ideal sampling
            t1 = time.time()
            cd = _cdfs(H, ref, Lam, E0, emax, K_KRYLOV)
            sk, trk = sample_cost(H, cd, E0, eps_list, seeds=seeds)
            p = psi ** 2
            cg = np.cumsum(p); cg /= cg[-1]
            ide, tri = sample_cost(H, [cg], E0, eps_list, seeds=seeds)
            labs = ["e1", "relE"][:len(eps_list)]
            for lab, e in zip(labs, eps_list):
                row[f"skqd_shots_{lab}"] = sk[e]["shots"]
                row[f"skqd_nsub_{lab}"] = sk[e]["nsub"]
                row[f"ideal_shots_{lab}"] = ide[e]["shots"]
                row[f"ideal_nsub_{lab}"] = ide[e]["nsub"]
            row["skqd_traj"] = trk
            row["ideal_traj"] = tri
            # weight of the ground state in the Krylov samples (mean over Krylov states)
            row["t_sample"] = time.time() - t1
            row["t"] = time.time() - t0
            _save("skqd_rel", c["name"], row)
            log(f"{c['name']}: SKQD shots {row['skqd_shots_e1']:.3g} nsub {row['skqd_nsub_e1']:.3g} | ideal "
                f"{row['ideal_shots_e1']:.3g}/{row['ideal_nsub_e1']:.3g} | TPM {row0['cost_tpm_e1']}"
                + (f" | relE eps={row['eps_relE']:.2e} TPM {row['cost_tpm_relE']} SCI {row['cost_sci_relE']}"
                   if 'eps_relE' in row else "") + f" t={row['t']:.0f}s")
        except Exception:
            log(f"{c0['name']}: FAILED\n" + traceback.format_exc())


# --------------------------------------------------------------------------------------
# (2) other orbital bases
# --------------------------------------------------------------------------------------

def molecule_case_orb(kind, R, orb):
    from pyscf import gto, scf, mcscf, ao2mo, mp, lo
    atoms, nfrozen = systems.molecule_geometry(kind, R)
    mol = gto.M(atom=atoms, basis="sto-3g", unit="Angstrom", verbose=0, symmetry=False)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.max_cycle = 300
    mf.kernel()
    mo1 = mf.stability()[0]
    if not np.allclose(mo1, mf.mo_coeff):
        mf.kernel(dm0=mf.make_rdm1(mo1, mf.mo_occ))
    norb = mol.nao - nfrozen
    nel = mol.nelectron - 2 * nfrozen
    C = mf.mo_coeff.copy()
    Cact = C[:, nfrozen:]
    if orb in ("mp2no", "cisdno"):
        from pyscf import ci
        solver = (mp.MP2 if orb == "mp2no" else ci.CISD)(mf, frozen=nfrozen if nfrozen else None)
        solver.kernel()
        dm = solver.make_rdm1()  # MO basis, full size
        dma = dm[nfrozen:, nfrozen:]
        occ, U = np.linalg.eigh(dma)
        U = U[:, np.argsort(-occ)]
        Cact = Cact @ U
    elif orb == "boys":
        Cact = lo.Boys(mol, Cact).kernel()
    C = np.hstack([C[:, :nfrozen], Cact])
    cas = mcscf.CASCI(mf, norb, nel)
    cas.mo_coeff = C
    h1, ecore = cas.get_h1eff(C)
    eri = ao2mo.restore(1, cas.get_h2eff(C), norb)
    nelec = (nel // 2, nel // 2)
    H = systems.det_hamiltonian(h1, eri, norb, nelec, ecore)
    ref = int(np.argmin(H.diagonal()))
    return dict(H=H, ref=ref, n=2 * norb, norb=norb, nelec=nelec, e_hf=mf.e_tot)


def run_orbitals(names, orbs=("cisdno", "boys"), log=print, tpm_max_dim=4900):
    for c0 in systems.case_list():
        if c0["name"] not in names or c0["group"] != "molecule":
            continue
        row0 = json.load(open(f"{CASES}/{c0['name']}.json"))
        for orb in orbs:
            key = f"{c0['name']}__{orb}"
            if _done("orbitals", key):
                continue
            t0 = time.time()
            try:
                c = molecule_case_orb(c0["kind"], c0["R"], orb)
                H = c["H"]
                ref = c["ref"]
                w, V, emax = P.exact_spectrum(H, nroots=3)
                psi = V[:, 0]
                E0, E1 = float(w[0]), float(w[1])
                Lam, gap = emax - E0, E1 - E0
                row = dict(name=c0["name"], orb=orb, family=c0["family"], group="molecule",
                           dim=H.shape[0], n_qubits=c["n"], R=c0["R"], E0=E0, E0_hf_basis=row0["E0"],
                           E_ref=float(H[ref, ref]), Lambda=Lam, gap=gap, eps=EPS)
                eps_r = REL * (row["E_ref"] - E0)
                row["eps_relE"] = eps_r
                row.update(supports(psi, ref, EPS, Lam))
                row.update({f"{k}_relE": v for k, v in supports(psi, ref, eps_r, Lam).items()})
                tail, _ = P.tail_curve(psi)
                n = c["n"]
                for pw in (1, 1.5, 2):
                    s = min(int(round(n ** pw)), len(tail) - 1)
                    row[f"tau2_n{pw}"] = float(tail[s])
                el = sorted(set([EPS, eps_r]))
                sc, traj = solvers.sci_cost(H, ref, E0, el)
                row["cost_sci_e1"] = sc[EPS]
                row["cost_sci_relE"] = sc[eps_r]
                row["sci_traj"] = traj
                if H.shape[0] <= tpm_max_dim:
                    window = int(min(20000, max(400, 5 * Lam / max(gap, 1e-12))))
                    tp, runs = solvers.tpm_cost(H, ref, E0, emax, el, tmax=max(20000, 3 * window),
                                                window=window, with_diag=False)
                    row["cost_tpm_e1"] = tp[EPS]["k_iter"]
                    row["cost_tpm_relE"] = tp[eps_r]["k_iter"]
                row["t"] = time.time() - t0
                _save("orbitals", key, row)
                log(f"{key}: dE0={E0 - row0['E0']:.1e} d2={row['d2_ref']:.3f} (HF {row0['d2_ref']:.3f}) "
                    f"s_tpm={row['s_tpm']} (HF {row0['s_tpm']}) SCI {row['cost_sci_e1']} (HF {row0['cost_sci_e1']}) "
                    f"TPM {row.get('cost_tpm_e1')} (HF {row0['cost_tpm_e1']}) t={row['t']:.0f}s")
            except Exception:
                log(f"{key}: FAILED\n" + traceback.format_exc())
