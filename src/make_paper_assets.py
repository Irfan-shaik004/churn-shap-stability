"""Generate LaTeX tables + number macros for the paper straight from results/ (no hand-typed numbers)."""
import json, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr

DS = {"telco": "Telco", "bank": "Bank"}
MODELS = ["LR", "RF", "XGB", "LGBM"]
out_macros = []


def mac(name, val):
    out_macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def load_share(d):
    s = pd.read_csv(f"results/{d}_shap.csv")
    p = s.pivot_table(index=["model", "seed"], columns="feature", values="mean_abs_shap")
    return p.div(p.sum(axis=1), axis=0)


def stats_for(share, pairs, k):
    rho, jac = [], []
    for a, b in pairs:
        rho.append(spearmanr(share.loc[a], share.loc[b]).correlation)
        jac.append(len(set(share.loc[a].nlargest(k).index) & set(share.loc[b].nlargest(k).index)) /
                   len(set(share.loc[a].nlargest(k).index) | set(share.loc[b].nlargest(k).index)))
    return np.mean(rho), np.std(rho), np.mean(jac), np.std(jac)


# ---- dataset facts
tel = pd.read_csv("data/telco.csv"); tel["TotalCharges"] = pd.to_numeric(tel["TotalCharges"], errors="coerce")
n_tel_raw = len(tel); tel = tel.dropna(subset=["TotalCharges"])
bank = pd.read_csv("data/bank.csv")
mac("TelcoRaw", f"{n_tel_raw:,}"); mac("TelcoN", f"{len(tel):,}"); mac("TelcoDropped", n_tel_raw - len(tel))
mac("TelcoChurn", f"{(tel.Churn=='Yes').mean()*100:.1f}"); mac("TelcoFeat", tel.shape[1] - 2)
mac("BankN", f"{len(bank):,}"); mac("BankChurn", f"{bank.Exited.mean()*100:.1f}"); mac("BankFeat", bank.shape[1] - 4)

# ---- performance table
rows = []
for d, dn in DS.items():
    m = pd.read_csv(f"results/{d}_metrics.csv")
    g = m.groupby("model")[["roc_auc", "pr_auc", "f1", "recall"]].agg(["mean", "std"])
    for mod in MODELS:
        r = [dn if mod == "LR" else "", mod]
        for met in ["roc_auc", "pr_auc", "f1", "recall"]:
            r.append(f"{g.loc[mod,(met,'mean')]:.3f} $\\pm$ {g.loc[mod,(met,'std')]:.3f}")
        rows.append(" & ".join(r) + r" \\")
    rows.append(r"\midrule") if d == "telco" else None
    for mod in MODELS:
        mac(f"{dn}{mod}AUC", f"{g.loc[mod,('roc_auc','mean')]:.3f}")
        mac(f"{dn}{mod}PR", f"{g.loc[mod,('pr_auc','mean')]:.3f}")
hdr = "\\begin{tabular}{llcccc}\n\\toprule\nDataset & Model & ROC-AUC & PR-AUC & F1 & Recall \\\\\n\\midrule\n"
open("paper/table_perf.tex", "w").write(hdr + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- stability tables (top-5 pre-specified, top-3 sensitivity)
rows = []
for d, dn in DS.items():
    sh = load_share(d); seeds = sorted({i[1] for i in sh.index})
    P = len(sh.columns); mac(f"{dn}P", P)
    wp = [((m, a), (m, b)) for m in MODELS for a, b in itertools.combinations(seeds, 2)]
    cp = [((a, s), (b, s)) for a, b in itertools.combinations(MODELS, 2) for s in seeds]
    treecp = [((a, s), (b, s)) for a, b in itertools.combinations(["RF", "XGB", "LGBM"], 2) for s in seeds]
    lrcp = [(("LR", s), (b, s)) for b in ["RF", "XGB", "LGBM"] for s in seeds]
    for lab, pairs in [("Within model, across seeds", wp), ("Across models, same seed (all 6 pairs)", cp),
                       ("Across tree models only", treecp), ("LR vs.\\ tree models", lrcp)]:
        r5 = stats_for(sh, pairs, 5); r3 = stats_for(sh, pairs, 3)
        rows.append(f"{dn if lab.startswith('Within') else ''} & {lab} & {r5[0]:.2f} $\\pm$ {r5[1]:.2f} & "
                    f"{r5[2]:.2f} $\\pm$ {r5[3]:.2f} & {r3[2]:.2f} $\\pm$ {r3[3]:.2f} \\\\")
        key = {"Within": "Within", "Across m": "Cross", "Across t": "Tree", "LR vs.\\": "LRTree"}[lab[:8] if lab[:8] in ("Across m", "Across t") else ("Within" if lab.startswith("Within") else "LR vs.\\")]
        mac(f"{dn}{key}Rho", f"{r5[0]:.2f}"); mac(f"{dn}{key}JacFive", f"{r5[2]:.2f}"); mac(f"{dn}{key}JacThree", f"{r3[2]:.2f}")
    if d == "telco":
        rows.append(r"\midrule")
hdr = "\\begin{tabular}{llccc}\n\\toprule\nDataset & Comparison & Spearman $\\rho$ & Top-5 Jaccard & Top-3 Jaccard \\\\\n\\midrule\n"
open("paper/table_stability.tex", "w").write(hdr + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- stable core at several k, and top-k frequency tables
for d, dn in DS.items():
    sh = load_share(d); ranks = sh.rank(axis=1, ascending=False)
    for k in (3, 5):
        fr = (ranks <= k).mean().sort_values(ascending=False)
        core = [f for f in fr.index if fr[f] >= 0.9]
        mac(f"{dn}CoreK{['Three','Five'][k==5]}", ", ".join(f"\\texttt{{{c}}}" for c in core) if core else "none")
    fr5 = (ranks <= 5).mean().sort_values(ascending=False)
    rows = [f"\\texttt{{{f}}} & {fr5[f]*100:.0f}\\% \\\\" for f in fr5.index[:7]]
    open(f"paper/table_freq_{d}.tex", "w").write("\n".join(rows) + "\n")

# ---- attribution share by model (top features)
for d, dn in DS.items():
    sh = load_share(d); ms = sh.groupby(level=0).mean().T[MODELS]
    top = sh.rank(axis=1, ascending=False).mean().sort_values().index[:6]
    rows = [f"\\texttt{{{f}}} & " + " & ".join(f"{100*ms.loc[f, m]:.1f}" for m in MODELS) + r" \\" for f in top]
    open(f"paper/table_share_{d}.tex", "w").write("\n".join(rows) + "\n")
    if d == "bank":
        mac("BankNOPLR", f"{100*ms.loc['NumOfProducts','LR']:.1f}")
        mac("BankNOPXGB", f"{100*ms.loc['NumOfProducts','XGB']:.1f}")
        mac("BankNOPLGBM", f"{100*ms.loc['NumOfProducts','LGBM']:.1f}")
        mac("BankNOPRF", f"{100*ms.loc['NumOfProducts','RF']:.1f}")

open("paper/macros.tex", "w").write("\n".join(out_macros) + "\n")
print("\n".join(out_macros))
