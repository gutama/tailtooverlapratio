"""Phase 3: rank predictors of classical cost on held-out cases."""
import json, glob, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import os as _os_root
ROOT = _os_root.environ.get("TTO_ROOT", _os_root.path.dirname(_os_root.path.dirname(_os_root.path.abspath(__file__))))

RES = ROOT + "/results/cases"
METHODS = ["tpm", "tpmdiag", "sci", "dmrg"]


def load(res=RES):
    rows = []
    for f in sorted(glob.glob(os.path.join(res, "*.json"))):
        r = json.load(open(f))
        for k in ("tpm_runs", "sci_traj", "dmrg_rec"):
            r.pop(k, None)
        rows.append(r)
    df = pd.DataFrame(rows).set_index("name")
    return df


def dmrg_full(df):
    """Bond dimension that represents any state exactly at the middle cut."""
    out = []
    for nm, r in df.iterrows():
        if r["group"] == "molecule":
            out.append(4 ** ((r["n_qubits"] // 2) // 2))
        elif r["group"] == "control":
            out.append(2 ** ((r["n_qubits"] - 1) // 2))
        else:
            out.append(2 ** (r["n_qubits"] // 2))
    return np.array(out, float)


def add_features(df):
    d = df.copy()
    # 1e-16 floor: tail weights below double-precision round-off are indistinguishable from 0
    L = lambda x: np.log10(np.clip(np.asarray(x, float), 1e-16, 1e30))
    d["log_dim"] = L(d["dim"])
    d["log_gamma"] = L(d["gamma"])
    d["log_gap"] = L(d["gap"])
    d["log_d2_ref"] = L(d["d2_ref"])
    d["log_d2_mr"] = L(d["d2_mr"])
    for k in (10, 100, 1000):
        d[f"log_tau2_k{k}"] = L(d[f"tau2_k{k}"].fillna(1e-16))
        d[f"log_ratio_ref_k{k}"] = L(d[f"ratio_ref_k{k}"].fillna(1e-16))
        d[f"log_ratio_mr_k{k}"] = L(d[f"ratio_mr_k{k}"].fillna(1e-16))
    for f in (0.001, 0.01, 0.1):
        d[f"log_tau2_f{f}"] = L(d[f"tau2_f{f}"])
    d["log_ratio_ref_f0.01"] = L(d["tau2_f0.01"] / d["d2_ref"])
    d["log_l1sq"] = L(d["l1"] ** 2)
    d["log_l1sq_frac"] = L(d["l1"] ** 2 / d["dim"])
    d["log_eff_configs"] = L(1 / d["ipr"])
    d["log_s_skqd"] = L(d["s_skqd"].clip(lower=1))
    d["log_s_tpm"] = L(d["s_tpm"].clip(lower=1))
    d["log_s_tpmgap"] = L(d["s_tpmgap"].clip(lower=1))
    d["log_k_thm7"] = L(d["k_thm7"].fillna(1e30))
    d["log_k_thm8"] = L(d["k_thm8"].fillna(1e30))
    d["log_ratio_at_skqd"] = L(d["ratio_at_skqd"])
    d["dmrg_full"] = dmrg_full(d)
    for m in METHODS:
        for lab in ("e0.1", "e1", "e10", "gap4"):
            col = f"cost_{m}_{lab}"
            if col not in d:
                continue
            c = d[col].astype(float)
            cap = d["dmrg_full"] if m == "dmrg" else d["dim"]
            d[col + "_cens"] = ~np.isfinite(c)
            c = np.where(np.isfinite(c), c, 2 * cap)  # failure -> twice the exact budget
            d[f"y_{m}_{lab}"] = np.log10(c)
            d[f"yfrac_{m}_{lab}"] = np.log10(c / cap)
    return d


PREDICTORS = {
    # name: list of feature columns (each model also gets log_dim unless 'nodim')
    "gap": ["log_gamma"],
    "overlap_HF": ["log_d2_ref"],
    "BASELINE gap+overlap": ["log_gamma", "log_d2_ref"],
    "tau2 (k=10)": ["log_tau2_k10"],
    "tau2 (k=100)": ["log_tau2_k100"],
    "tau2 (1% of configs)": ["log_tau2_f0.01"],
    "tau2/delta2 HF (k=10)": ["log_ratio_ref_k10"],
    "tau2/delta2 HF (k=100)": ["log_ratio_ref_k100"],
    "tau2/delta2 HF (1% of configs)": ["log_ratio_ref_f0.01"],
    "tau2/delta2 MR (k=100)": ["log_ratio_mr_k100"],
    "tau2/delta2 at SKQD support": ["log_ratio_at_skqd"],
    "SKQD support s(eps)": ["log_s_skqd"],
    "TPM tail-condition support": ["log_s_tpm"],
    "TPM gapped-condition support": ["log_s_tpmgap"],
    "Thm 7 k": ["log_k_thm7"],
    "Thm 8 k": ["log_k_thm8"],
    "l1 norm^2": ["log_l1sq"],
    "inverse participation": ["log_eff_configs"],
    "half-system entanglement": ["S_half"],
    "stabilizer Renyi M2": ["M2"],
    "BASELINE + tau2/delta2 (k=100)": ["log_gamma", "log_d2_ref", "log_ratio_ref_k100"],
    "BASELINE + SKQD support": ["log_gamma", "log_d2_ref", "log_s_skqd"],
    "BASELINE + entanglement": ["log_gamma", "log_d2_ref", "S_half"],
}


def fit_predict(Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    A = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
    coef, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    B = np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd])
    return B @ coef


def evaluate(d, target, feats, with_dim=True, scheme="lofo", n_rep=20, seed=0):
    cols = list(feats) + (["log_dim"] if with_dim else [])
    X = d[cols].to_numpy(float)
    y = d[target].to_numpy(float)
    ok = np.all(np.isfinite(X), 1) & np.isfinite(y)
    X, y, fam = X[ok], y[ok], d["family"].to_numpy()[ok]
    preds = np.full(len(y), np.nan)
    if scheme == "lofo":
        for f in np.unique(fam):
            te = fam == f
            preds[te] = fit_predict(X[~te], y[~te], X[te])
        rmse = np.sqrt(np.mean((preds - y) ** 2))
        rho = spearmanr(preds, y).correlation
        return rmse, rho, preds, y
    rng = np.random.default_rng(seed)
    rm, rh = [], []
    for _ in range(n_rep):
        perm = rng.permutation(len(y))
        folds = np.array_split(perm, 5)
        p = np.full(len(y), np.nan)
        for te in folds:
            tr = np.setdiff1d(perm, te)
            p[te] = fit_predict(X[tr], y[tr], X[te])
        rm.append(np.sqrt(np.mean((p - y) ** 2)))
        rh.append(spearmanr(p, y).correlation)
    return float(np.mean(rm)), float(np.mean(rh)), None, y


def within_family_spearman(d, target, col, min_n=4):
    out = []
    for f, g in d.groupby("family"):
        g = g[np.isfinite(g[col]) & np.isfinite(g[target])]
        if len(g) >= min_n and g[col].nunique() > 1 and g[target].nunique() > 1:
            out.append(spearmanr(g[col], g[target]).correlation)
    return float(np.nanmean(out)) if out else np.nan


def ranking_table(d, target, subset=None, with_dim=True):
    dd = d if subset is None else d[subset]
    rows = []
    for nm, feats in PREDICTORS.items():
        r1, h1, _, _ = evaluate(dd, target, feats, with_dim, "lofo")
        r5, h5, _, _ = evaluate(dd, target, feats, with_dim, "kfold")
        wf = within_family_spearman(dd, target, feats[-1]) if len(feats) == 1 else np.nan
        rows.append(dict(predictor=nm, rmse_lofo=r1, spearman_lofo=h1, rmse_5fold=r5,
                         spearman_5fold=h5, within_family_spearman=wf))
    r0, h0, _, _ = evaluate(dd, target, [], True, "lofo") if with_dim else (np.nan, np.nan, 0, 0)
    r05, h05, _, _ = evaluate(dd, target, [], True, "kfold") if with_dim else (np.nan, np.nan, 0, 0)
    rows.append(dict(predictor="size only (log dim)", rmse_lofo=r0, spearman_lofo=h0,
                     rmse_5fold=r05, spearman_5fold=h05, within_family_spearman=np.nan))
    return pd.DataFrame(rows).sort_values("rmse_lofo")


def lofo_predictions(d, target, feats, with_dim=True):
    cols = list(feats) + (["log_dim"] if with_dim else [])
    sub = d[cols + [target, "family"]].replace([np.inf, -np.inf], np.nan).dropna()
    X = sub[cols].to_numpy(float)
    y = sub[target].to_numpy(float)
    fam = sub["family"].to_numpy()
    p = np.full(len(y), np.nan)
    for f in np.unique(fam):
        te = fam == f
        p[te] = fit_predict(X[~te], y[~te], X[te])
    return pd.Series(p, index=sub.index), pd.Series(y, index=sub.index)


def paired_bootstrap(d, target, feats_a, feats_b, n_boot=4000, seed=1):
    """Difference in held-out (leave-one-family-out) RMSE, A minus B, with a 95% interval from
    resampling cases (predictions fixed)."""
    pa, y = lofo_predictions(d, target, feats_a)
    pb, _ = lofo_predictions(d, target, feats_b)
    idx = pa.index.intersection(pb.index)
    ea = (pa[idx] - y[idx]).to_numpy() ** 2
    eb = (pb[idx] - y[idx]).to_numpy() ** 2
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        s = rng.integers(0, len(idx), len(idx))
        diffs.append(np.sqrt(ea[s].mean()) - np.sqrt(eb[s].mean()))
    diffs = np.array(diffs)
    return float(np.sqrt(ea.mean()) - np.sqrt(eb.mean())), np.percentile(diffs, [2.5, 97.5]), len(idx)
