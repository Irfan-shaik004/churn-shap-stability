"""Ablation: does fixing LR's misspecification (NumOfProducts as categorical, Age^2) restore agreement with trees on Bank?"""
import sys, warnings
sys.path.insert(0, "src")
import numpy as np, pandas as pd, shap
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
import pipeline as P

warnings.filterwarnings("ignore")
X, y = P.load("bank")
X["Age2"] = X["Age"] ** 2
X["NumOfProducts"] = X["NumOfProducts"].astype(str)          # treat as categorical
Xo, groups = P.encode(X)
groups["Age"] = groups["Age"] + groups.pop("Age2")
cols = list(Xo.columns)
ref = pd.read_csv("results/bank_shap.csv")
refp = ref.pivot_table(index=["model", "seed"], columns="feature", values="mean_abs_shap")
refsh = refp.div(refp.sum(axis=1), axis=0)

rows = []
for s in range(10):
    Xtr, Xte, ytr, yte = train_test_split(Xo, y, test_size=0.2, stratify=y, random_state=s)
    sc = StandardScaler().fit(Xtr)
    A = pd.DataFrame(sc.transform(Xtr), columns=cols, index=Xtr.index)
    B = pd.DataFrame(sc.transform(Xte), columns=cols, index=Xte.index)
    m = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=s).fit(A, ytr)
    p = m.predict_proba(B)[:, 1]
    sv = pd.DataFrame(P.shap_values("LR", m, A, B), columns=cols)
    imp = pd.Series({g: sv[c].sum(axis=1).abs().mean() for g, c in groups.items()})
    sh = imp / imp.sum()
    r = dict(seed=s, auc=roc_auc_score(yte, p), pr=average_precision_score(yte, p), nop=sh["NumOfProducts"])
    for t in ["XGB", "LGBM", "RF"]:
        ref_vec = refsh.loc[(t, s)]
        r[f"rho_{t}"] = spearmanr(sh[ref_vec.index], ref_vec).correlation
    rows.append(r)
d = pd.DataFrame(rows)
d.to_csv("results/bank_lr_ablation.csv", index=False)
print(d.mean().round(3).to_string())
r = d[["rho_XGB", "rho_LGBM", "rho_RF"]].mean().mean()
with open("paper/macros_ablation.tex", "w") as f:
    f.write(f"\\newcommand{{\\AblAUC}}{{{d.auc.mean():.3f}}}\n\\newcommand{{\\AblPR}}{{{d.pr.mean():.3f}}}\n"
            f"\\newcommand{{\\AblNOP}}{{{100*d.nop.mean():.1f}}}\n\\newcommand{{\\AblRho}}{{{r:.2f}}}\n")
