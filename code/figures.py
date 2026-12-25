"""Figures for the report (called from a cell after the helpers are loaded)."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mt

GROUP_STYLE = {"molecule": ("#1f5fa8", "o", "Molecule"), "spin": ("#6b6b6b", "s", "Spin model"),
               "control": ("#c8501e", "^", "Factoring-style control")}

SHOW = ["SKQD support s(eps)", "TPM tail-condition support", "TPM gapped-condition support",
        "tau2/delta2 HF (k=100)", "tau2/delta2 MR (k=100)", "tau2/delta2 at SKQD support",
        "tau2 (k=100)", "l1 norm^2", "half-system entanglement", "stabilizer Renyi M2",
        "Thm 8 k", "overlap_HF", "gap", "BASELINE gap+overlap", "size only (log dim)"]
NICE = {"SKQD support s(eps)": "support for τ² ≤ ε/4Λ (SKQD condition)",
        "TPM tail-condition support": "support for τ²/δ² ≤ ε/Λ (TPM condition)",
        "TPM gapped-condition support": "support for TPM gapped condition",
        "tau2/delta2 HF (k=100)": "τ²/δ² at k = 100, HF start",
        "tau2/delta2 MR (k=100)": "τ²/δ² at k = 100, multi-ref. start",
        "tau2/delta2 at SKQD support": "τ²/δ² at the SKQD support",
        "tau2 (k=100)": "τ² at k = 100",
        "l1 norm^2": "ℓ₁ norm²",
        "half-system entanglement": "half-system entanglement",
        "stabilizer Renyi M2": "stabilizer Rényi entropy M₂",
        "Thm 8 k": "k required by Theorem 8",
        "overlap_HF": "overlap δ² with HF",
        "gap": "relative gap",
        "BASELINE gap+overlap": "baseline: gap + HF overlap",
        "size only (log dim)": "size only"}


def ranking_figure(tables, path, methods=("tpm", "sci", "dmrg"),
                   titles=("Truncated power method", "Selected CI", "DMRG")):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.9), sharey=True, layout="constrained")
    order = SHOW
    y = np.arange(len(order))[::-1]
    for ax, m, ttl in zip(axes, methods, titles):
        t = tables[m].set_index("predictor")
        v = t.loc[order, "rmse_lofo"].to_numpy()
        base = t.loc["BASELINE gap+overlap", "rmse_lofo"]
        size = t.loc["size only (log dim)", "rmse_lofo"]
        cols = ["#c8501e" if ("support" in o and "SKQD support" not in o.replace("τ²/δ² at the SKQD support", "")) else "#1f5fa8" for o in order]
        cols = []
        for o in order:
            if o.startswith("BASELINE") or o.startswith("size"):
                cols.append("#6b6b6b")
            elif "support" in o and "at SKQD" not in o:
                cols.append("#c8501e")
            else:
                cols.append("#1f5fa8")
        ax.hlines(y, 0, v, color="#d0d0d0", lw=0.8, zorder=1)
        ax.scatter(v, y, c=cols, s=18, zorder=3)
        ax.axvline(base, color="#6b6b6b", ls="--", lw=0.8, zorder=0)
        ax.set_title(ttl)
        ax.set_xlabel("held-out error, log₁₀ cost")
        ax.set_xlim(0, max(1.6, np.nanmax(v) * 1.05))
        ax.margins(y=0.03)
    axes[0].set_yticks(y, [NICE[o] for o in order])
    fig.savefig(path)
    return fig


def scatter_figure(d, path, pred_col="log_s_tpm", methods=("tpm", "sci", "dmrg"),
                   titles=("Truncated power method", "Selected CI", "DMRG"), xlabel=None):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), layout="constrained")
    for ax, m, ttl in zip(axes, methods, titles):
        for g, (c, mk, lab) in GROUP_STYLE.items():
            s = d[d.group == g]
            ax.scatter(10 ** s[pred_col], 10 ** s[f"y_{m}_e1"], c=c, marker=mk, s=14, label=lab,
                       alpha=0.85, linewidths=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        if m != "dmrg":
            lo = min(ax.get_xlim()[0], ax.get_ylim()[0]); hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
            ax.plot([lo, hi], [lo, hi], color="#b0b0b0", lw=0.7, zorder=0)
        ax.set_title(ttl)
        ax.set_xlabel(xlabel or "support for τ²/δ² ≤ ε/Λ")
        ax.set_ylabel({"tpm": "configurations kept", "sci": "determinants", "dmrg": "bond dimension"}[m])
        ax.margins(0.05)
    axes[0].legend(loc="upper left", handletextpad=0.2, borderaxespad=0.2)
    fig.savefig(path)
    return fig


def regime_figure(t, path):
    """Per size series: delta^2, tau^2 at s = n, the TPM/SKQD support ratio, and the gap."""
    series = [s for s in t.series.dropna().unique()]
    mol = sorted([s for s in series if s.startswith("H-chain")])
    oth = sorted([s for s in series if not s.startswith("H-chain")])
    blues = plt.cm.Blues(np.linspace(0.45, 0.95, len(mol)))
    style = {s: dict(color=blues[i], marker="o", ls="-") for i, s in enumerate(mol)}
    other_cols = {"Heisenberg chain": ("#3a3a3a", "s", "-"),
                  "J1-J2 chain J2=0.25": ("#3a3a3a", "D", "--"), "J1-J2 chain J2=0.50": ("#3a3a3a", "v", "--"),
                  "J1-J2 chain J2=0.80": ("#3a3a3a", "P", "--"),
                  "Random 2-local seed 1": ("#8a8a8a", "x", ":"), "Random 2-local seed 2": ("#8a8a8a", "+", ":"),
                  "Factoring-style beta=0.3": ("#c8501e", "^", "-"), "Factoring-style beta=1.0": ("#c8501e", "<", "--")}
    for s in oth:
        c, mk, ls = other_cols.get(s, ("#000", "o", "-"))
        style[s] = dict(color=c, marker=mk, ls=ls)
    t = t.copy()
    t["sep"] = t["s_tpm"] / t["s_skqd"].clip(lower=1)
    panels = [("d2_ref", "Overlap δ² with reference"),
              ("tau2_n1", "Tail τ² beyond top n configs"),
              ("sep", "TPM ÷ SKQD support needed"),
              ("gap", "Spectral gap Δ")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.9), layout="constrained")
    for ax, (col, lab) in zip(axes, panels):
        for s in mol + oth:
            g = t[t.series == s].sort_values("n")
            ax.plot(g["n"], np.clip(g[col], 1e-12, None), ms=3, lw=0.9, label=s, **style[s])
        ax.set_yscale("log")
        ax.set_xlabel("qubits")
        ax.set_title(lab)
        ax.margins(0.05)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=4)
    fig.savefig(path)
    return fig
