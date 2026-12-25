"""Analysis of the three pre-submission tests: SKQD sample cost, orbital bases, relative target."""
import json, glob, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import analysis as A
import os as _os_root
ROOT = _os_root.environ.get("TTO_ROOT", _os_root.path.dirname(_os_root.path.dirname(_os_root.path.abspath(__file__))))

BASE = ROOT + "/results"
EXTRA = BASE + "/extra"
L = lambda x: np.log10(np.clip(np.asarray(x, float), 1e-16, 1e30))


def _load_dir(sub):
    rows = []
    for f in sorted(glob.glob(f"{EXTRA}/{sub}/*.json")):
        r = json.load(open(f))
        for k in list(r):
            if k.endswith("traj"):
                r.pop(k)
        rows.append(r)
    return pd.DataFrame(rows)


def cases():
    return A.add_features(A.load())


# ---------- Test 1: SKQD sample cost ----------
def skqd_table():
    s = _load_dir("skqd_rel").set_index("name")
    c = cases()
    keep = ["family", "group", "dim", "n_qubits", "s_skqd", "s_tpm", "d2_ref", "ratio_ref_k100",
            "cost_tpm_e1", "cost_sci_e1", "cost_dmrg_e1"]
    t = c[keep].join(s[["skqd_shots_e1", "skqd_nsub_e1", "ideal_shots_e1", "ideal_nsub_e1"]], how="inner")
    # for controls eps_abs (e1) is already gap/4
    t["classical_best"] = t[["cost_tpm_e1", "cost_sci_e1"]].min(1)
    t["skqd_reached"] = np.isfinite(t["skqd_nsub_e1"].astype(float))
    t["ideal_reached"] = np.isfinite(t["ideal_nsub_e1"].astype(float))
    t["nsub_over_tpm"] = t["skqd_nsub_e1"] / t["cost_tpm_e1"]
    t["nsub_over_best"] = t["skqd_nsub_e1"] / t["classical_best"]
    t["ideal_over_best"] = t["ideal_nsub_e1"] / t["classical_best"]
    return t


def skqd_summary(t):
    out = {}
    out["n"] = len(t)
    out["skqd_reached"] = int(t["skqd_reached"].sum())
    out["ideal_reached"] = int(t["ideal_reached"].sum())
    r = t[t["skqd_reached"]]
    out["rho_nsub_tpm"] = spearmanr(r["skqd_nsub_e1"], r["cost_tpm_e1"]).correlation
    out["rho_nsub_s_skqd"] = spearmanr(r["skqd_nsub_e1"], r["s_skqd"]).correlation
    out["rho_shots_s_skqd"] = spearmanr(r["skqd_shots_e1"], r["s_skqd"]).correlation
    out["rho_shots_s_tpm"] = spearmanr(r["skqd_shots_e1"], r["s_tpm"]).correlation
    by = {}
    for g, gg in t.groupby("group"):
        rr = gg[gg["skqd_reached"]]
        by[g] = dict(n=len(gg), reached=len(rr),
                     med_nsub_over_tpm=float(np.median(rr["nsub_over_tpm"])) if len(rr) else np.nan,
                     med_nsub_over_best=float(np.median(rr["nsub_over_best"])) if len(rr) else np.nan,
                     min_nsub_over_best=float(np.min(rr["nsub_over_best"])) if len(rr) else np.nan)
    out["by_group"] = by
    out["n_skqd_2x_cheaper"] = int((r["nsub_over_best"] < 0.5).sum())
    ri = t[t["ideal_reached"]]
    out["n_ideal_2x_cheaper"] = int((ri["ideal_over_best"] < 0.5).sum())
    out["med_ideal_over_best"] = float(np.median(ri["ideal_over_best"]))
    # does the ratio predict where sampling beats classical?
    rr = r[r["group"] != "control"]
    out["rho_adv_ratio"] = spearmanr(L(rr["nsub_over_best"]), L(rr["ratio_ref_k100"].fillna(1e-16))).correlation
    out["rho_adv_d2"] = spearmanr(L(rr["nsub_over_best"]), L(rr["d2_ref"])).correlation
    return out


# ---------- Test 3: relative accuracy target ----------
REL_PRED = {
    "TPM tail-condition support": ["log_s_tpm_r"],
    "SKQD support s(eps)": ["log_s_skqd_r"],
    "l1 norm^2": ["log_l1sq_r"],
    "tau2 (k=100)": ["log_tau2_r"],
    "tau2/delta2 HF (k=100)": ["log_ratio_r"],
    "BASELINE gap+overlap": ["log_gamma", "log_d2_ref"],
}


def rel_frame():
    s = _load_dir("skqd_rel").set_index("name")
    s = s[np.isfinite(s["eps_relE"].astype(float))] if "eps_relE" in s else s
    c = cases()
    d = c[["family", "group", "dim", "log_dim", "log_gamma", "log_d2_ref", "dmrg_full"]].join(
        s[["eps_relE", "s_tpm_relE", "s_skqd_relE", "l1sq_relE", "tau2_k100_relE", "ratio_k100_relE",
           "cost_tpm_relE", "cost_sci_relE", "cost_dmrg_relE"]], how="inner")
    d = d[d["group"] != "control"].copy()
    d["log_s_tpm_r"] = L(d["s_tpm_relE"].astype(float).clip(lower=1))
    d["log_s_skqd_r"] = L(d["s_skqd_relE"].astype(float).clip(lower=1))
    d["log_l1sq_r"] = L(d["l1sq_relE"])
    d["log_tau2_r"] = L(d["tau2_k100_relE"].astype(float).fillna(1e-16))
    d["log_ratio_r"] = L(d["ratio_k100_relE"].astype(float).fillna(1e-16))
    for m in ("tpm", "sci", "dmrg"):
        c_ = d[f"cost_{m}_relE"].astype(float)
        cap = d["dmrg_full"] if m == "dmrg" else d["dim"]
        d[f"cens_{m}"] = ~np.isfinite(c_)
        d[f"y_{m}"] = np.log10(np.where(np.isfinite(c_), c_, 2 * cap))
    return d


def rel_ranking(d):
    rows = []
    for m in ("tpm", "sci", "dmrg"):
        for nm, f in REL_PRED.items():
            r, h, _, _ = A.evaluate(d, f"y_{m}", f, True, "lofo")
            rows.append(dict(method=m, predictor=nm, rmse=r, spearman=h))
        r, h, _, _ = A.evaluate(d, f"y_{m}", [], True, "lofo")
        rows.append(dict(method=m, predictor="size only (log dim)", rmse=r, spearman=h))
    return pd.DataFrame(rows)


# ---------- Test 2: orbital bases ----------
def orb_frame():
    o = _load_dir("orbitals")
    c = cases()
    mol = c[c["group"] == "molecule"]
    hf = pd.DataFrame(dict(name=mol.index, orb="hf", family=mol["family"].values, dim=mol["dim"].values,
                           n_qubits=mol["n_qubits"].values, gamma=mol["gamma"].values,
                           d2_ref=mol["d2_ref"].values, s_tpm=mol["s_tpm"].values,
                           s_skqd=mol["s_skqd"].values, tau2_k100=mol["tau2_k100"].values,
                           ratio_k100=mol["ratio_ref_k100"].values, l1sq=(mol["l1"] ** 2).values,
                           cost_sci_e1=mol["cost_sci_e1"].values, cost_tpm_e1=mol["cost_tpm_e1"].values))
    o["gamma"] = o["gap"] / o["Lambda"]
    o = o[[c_ for c_ in hf.columns if c_ in o.columns] + [c_ for c_ in ("R", "tau2_n1", "tau2_n1.5", "tau2_n2")
                                                        if c_ in o.columns]]
    d = pd.concat([hf, o], ignore_index=True)
    d["log_dim"] = L(d["dim"])
    d["log_gamma"] = L(d["gamma"])
    d["log_d2_ref"] = L(d["d2_ref"])
    d["log_s_tpm"] = L(d["s_tpm"].astype(float).clip(lower=1))
    d["log_s_skqd"] = L(d["s_skqd"].astype(float).clip(lower=1))
    d["log_tau2"] = L(d["tau2_k100"].astype(float).fillna(1e-16))
    d["log_ratio"] = L(d["ratio_k100"].astype(float).fillna(1e-16))
    d["log_l1sq"] = L(d["l1sq"])
    for m in ("sci", "tpm"):
        d[f"y_{m}"] = L(d[f"cost_{m}_e1"].astype(float))
    return d


ORB_PRED = {
    "TPM tail-condition support": ["log_s_tpm"],
    "SKQD support s(eps)": ["log_s_skqd"],
    "l1 norm^2": ["log_l1sq"],
    "tau2 (k=100)": ["log_tau2"],
    "tau2/delta2 HF (k=100)": ["log_ratio"],
    "overlap only": ["log_d2_ref"],
}


def orb_ranking(d):
    rows = []
    for m in ("sci", "tpm"):
        dd = d[np.isfinite(d[f"y_{m}"])]
        for nm, f in ORB_PRED.items():
            r, h, _, _ = A.evaluate(dd, f"y_{m}", f, True, "lofo")
            per = {}
            for b, g in dd.groupby("orb"):
                per[b] = spearmanr(g[f[0]], g[f"y_{m}"]).correlation
            rows.append(dict(method=m, predictor=nm, rmse_pooled=r, spearman_pooled=h, n=len(dd),
                             **{f"rho_{b}": v for b, v in per.items()}))
        r, h, _, _ = A.evaluate(dd, f"y_{m}", [], True, "lofo")
        rows.append(dict(method=m, predictor="size only (log dim)", rmse_pooled=r, spearman_pooled=h, n=len(dd)))
    return pd.DataFrame(rows)


def orb_deltas(d):
    """Across bases for the same system: does the change in a predictor track the change in cost?"""
    w = d.pivot_table(index="name", columns="orb",
                      values=["log_s_tpm", "log_ratio", "log_tau2", "log_d2_ref", "y_sci", "y_tpm"])
    out = {}
    for b in ("cisdno", "boys"):
        if ("y_sci", b) not in w:
            continue
        dy = w[("y_sci", b)] - w[("y_sci", "hf")]
        res = {"med_dy_sci": float(np.nanmedian(dy)), "n": int(dy.notna().sum())}
        for p in ("log_s_tpm", "log_ratio", "log_tau2", "log_d2_ref"):
            dp = w[(p, b)] - w[(p, "hf")]
            ok = dp.notna() & dy.notna()
            res[f"rho_d_{p}"] = spearmanr(dp[ok], dy[ok]).correlation
        out[b] = res
    return out


def orb_regime(d):
    """H-chain slopes per qubit of log10 d2, log10 tau2_s and log10 tau2_s/d2 at fixed R, by basis,
    for s = n and s = n^1.5; points where s >= dim/2 are left out (tail not resolved)."""
    h = d[(d["family"] == "Hchain")].copy()
    rows = []
    for (b, R), g in h[h["orb"].isin(["cisdno", "boys"])].groupby(["orb", "R"]):
        g = g.sort_values("n_qubits")
        row = dict(orb=b, R=R, n_max=int(g["n_qubits"].max()))
        x = g["n_qubits"].to_numpy(float)
        row["slope_log_d2"] = np.polyfit(x, L(g["d2_ref"]), 1)[0] if len(g) >= 3 else np.nan
        row["d2_at_nmax"] = float(g["d2_ref"].iloc[-1])
        for p, col in ((1, "tau2_n1"), (1.5, "tau2_n1.5")):
            gg = g[np.round(g["n_qubits"] ** p) < g["dim"] / 2]
            if len(gg) < 3:
                row[f"slope_log_tau2_n{p}"] = row[f"slope_log_ratio_n{p}"] = np.nan
                continue
            xx = gg["n_qubits"].to_numpy(float)
            t2 = gg[col].astype(float).fillna(1e-16)
            row[f"slope_log_tau2_n{p}"] = np.polyfit(xx, L(t2), 1)[0]
            row[f"slope_log_ratio_n{p}"] = np.polyfit(xx, L(t2 / gg["d2_ref"]), 1)[0]
            row[f"ratio_n{p}_at_nmax"] = float(t2.iloc[-1] / gg["d2_ref"].iloc[-1])
            row[f"points_n{p}"] = len(gg)
        row["in_regime_n1"] = bool(row["slope_log_tau2_n1"] < 0 and row["slope_log_d2"] < 0
                                   and row["slope_log_ratio_n1"] > -0.02 and row.get("ratio_n1_at_nmax", 0) >= 0.1)
        rows.append(row)
    return pd.DataFrame(rows)
