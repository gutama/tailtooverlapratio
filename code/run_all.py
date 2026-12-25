"""Phases 1-2 for a list of cases; one JSON per case in results/cases/ (skips finished cases).
Usage from a cell:  run_all.main(names, threads)"""
import os, json, time, traceback
import numpy as np
import systems, solvers, phase1
import os as _os_root
ROOT = _os_root.environ.get("TTO_ROOT", _os_root.path.dirname(_os_root.path.dirname(_os_root.path.abspath(__file__))))

RES = ROOT + "/results/cases"
CACHE = os.environ.get("TTO_CACHE", os.path.join(ROOT, ".cache", "psi"))


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def run_case(case, threads=2, log=print):
    row, c, psi = phase1.compute(case, CACHE, log=log)
    E0, gap, eps = row["E0"], row["gap"], row["eps_abs"]
    eps_list = sorted(set([0.1 * eps, eps, 10 * eps, gap / 4]))
    labels = {0.1 * eps: "e0.1", eps: "e1", 10 * eps: "e10", gap / 4: "gap4"}
    if c["group"] == "control":
        eps_list = [0.1 * eps, eps, 10 * eps]
        labels = {0.1 * eps: "e0.1", eps: "e1", 10 * eps: "e10"}
    row["eps_list"] = {labels[e]: e for e in eps_list}
    H = c["H"]
    window = int(min(20000, max(400, 5 * row["Lambda"] / max(gap, 1e-12))))
    row["tpm_window"] = window
    t = time.time()
    tp, runs = solvers.tpm_cost(H, c["ref"], E0, row["Emax"], eps_list, tmax=max(20000, 3 * window),
                                window=window)
    row["t_tpm"] = time.time() - t
    for e in eps_list:
        row[f"cost_tpm_{labels[e]}"] = tp[e]["k_iter"]
        row[f"cost_tpmdiag_{labels[e]}"] = tp[e]["k_diag"]
    row["tpm_runs"] = {str(k): v for k, v in runs.items()}
    t = time.time()
    sc, traj = solvers.sci_cost(H, c["ref"], E0, eps_list)
    row["t_sci"] = time.time() - t
    for e in eps_list:
        row[f"cost_sci_{labels[e]}"] = sc[e]
    row["sci_traj"] = traj
    t = time.time()
    if c["group"] == "molecule":
        c["order"] = phase1.molecule_order(c)
    prob = solvers.DMRGProblem(c, f"/tmp/b2run/{c['name']}", n_threads=threads)
    dc, rec = solvers.dmrg_cost(prob, E0, eps_list)
    row["t_dmrg"] = time.time() - t
    for e in eps_list:
        row[f"cost_dmrg_{labels[e]}"] = dc[e]
    row["dmrg_rec"] = rec
    log(f"  {c['name']}: TPM {row['cost_tpm_e1']} (diag {row['cost_tpmdiag_e1']}, {row['t_tpm']:.0f}s)  "
        f"SCI {row['cost_sci_e1']} ({row['t_sci']:.0f}s)  DMRG {row['cost_dmrg_e1']} ({row['t_dmrg']:.0f}s)")
    return row


def main(names, threads=2, log=print):
    os.makedirs(RES, exist_ok=True)
    cases = {c["name"]: c for c in systems.case_list()}
    for nm in names:
        out = os.path.join(RES, f"{nm}.json")
        if os.path.exists(out):
            continue
        try:
            row = run_case(cases[nm], threads=threads, log=log)
            with open(out + ".tmp", "w") as f:
                json.dump(_clean(row), f)
            os.replace(out + ".tmp", out)
        except Exception:
            log(f"FAILED {nm}\n{traceback.format_exc()}")
