"""Phase 3 key check: does any family move into the regime of paper Sec. 4.2 as size grows?
Regime: at a polynomial support budget s(n), tau_s^2 -> 0 and delta^2 -> 0 while tau_s^2/delta^2
stays Omega(1), with the gap closing."""
import os
import numpy as np
import pandas as pd
import os as _os_root
ROOT = _os_root.environ.get("TTO_ROOT", _os_root.path.dirname(_os_root.path.dirname(_os_root.path.abspath(__file__))))

CACHE = os.environ.get("TTO_CACHE", os.path.join(ROOT, ".cache", "psi"))


def series_key(r):
    f = r["family"]
    if f == "Hchain":
        return f"H-chain R={r['R']:.2f}"
    if f == "J1J2":
        return f"J1-J2 chain J2={r.name.split('_J')[-1]}"
    if f == "Random2L":
        return f"Random 2-local seed {r.name[-1]}"
    if f == "FKfactor":
        return f"Factoring-style beta={r.name.split('_b')[-1]}"
    if f == "Heisenberg":
        return "Heisenberg chain"
    return None  # single-size families (N2, H2O, C2, 4x4) have no size trend


def support_table(df, powers=(1, 1.5, 2)):
    rows = []
    for nm, r in df.iterrows():
        z = np.load(os.path.join(CACHE, f"{nm}.npz"))
        tail = z["tail"]
        n = int(r["n_qubits"])
        out = dict(name=nm, series=series_key(r), group=r["group"], family=r["family"], n=n,
                   d2_ref=r["d2_ref"], gap=r["gap"], gamma=r["gamma"], dim=r["dim"])
        for p in powers:
            s = min(int(round(n ** p)), len(tail) - 1)
            out[f"tau2_n{p}"] = tail[s]
            out[f"ratio_n{p}"] = tail[s] / max(r["d2_ref"], 1e-16)
            out[f"sfrac_n{p}"] = s / r["dim"]
        out["s_skqd"] = r["s_skqd"]
        out["s_tpm"] = r["s_tpm"]
        out["ratio_at_skqd"] = r["ratio_at_skqd"]
        out["tau2_at_skqd"] = tail[max(1, int(r["s_skqd"]))]
        rows.append(out)
    return pd.DataFrame(rows)


def slopes(t, powers=(1, 1.5, 2)):
    """Per series: least-squares slope of log10(quantity) vs qubit number."""
    res = []
    for key, g in t[t.series.notna()].groupby("series"):
        g = g.sort_values("n")
        if len(g) < 3:
            continue
        x = g["n"].to_numpy(float)
        row = dict(series=key, group=g["group"].iloc[0], n_min=int(x.min()), n_max=int(x.max()),
                   points=len(g))
        def sl(col):
            y = np.log10(np.clip(g[col].to_numpy(float), 1e-16, None))
            return np.polyfit(x, y, 1)[0]
        row["slope_log_d2"] = sl("d2_ref")
        row["slope_log_gap"] = sl("gap")
        row["slope_log_s_skqd"] = sl("s_skqd")
        row["slope_log_ratio_at_skqd"] = sl("ratio_at_skqd")
        row["ratio_at_skqd_nmax"] = g["ratio_at_skqd"].iloc[-1]
        row["sfrac_skqd_nmax"] = g["s_skqd"].iloc[-1] / g["dim"].iloc[-1]
        for p in powers:
            row[f"slope_log_tau2_n{p}"] = sl(f"tau2_n{p}")
            row[f"slope_log_ratio_n{p}"] = sl(f"ratio_n{p}")
            row[f"ratio_n{p}_at_nmax"] = g[f"ratio_n{p}"].iloc[-1]
            row[f"tau2_n{p}_at_nmax"] = g[f"tau2_n{p}"].iloc[-1]
            row[f"tau2_n{p}_resolved"] = bool((g[f"sfrac_n{p}"] < 0.5).all())
            # regime: tau^2 and delta^2 both falling, ratio not falling, ratio at least 0.1, gap closing
            row[f"in_regime_n{p}"] = bool(row[f"slope_log_tau2_n{p}"] < 0 and row["slope_log_d2"] < 0
                                          and row[f"slope_log_ratio_n{p}"] > -0.02
                                          and row[f"ratio_n{p}_at_nmax"] >= 0.1
                                          and row["slope_log_gap"] < 0)
        res.append(row)
    return pd.DataFrame(res)
