"""SHAP stability study for churn prediction.

Protocol (per dataset):
  - N_SEEDS repeats of: stratified 80/20 split (seed s) -> fit 4 models (model seed s)
    -> test metrics -> SHAP on the held-out test set.
  - One-hot columns are grouped back to original features (signed SHAP summed per
    group, then mean |.|) so rankings are comparable across models and seeds.
Outputs (results/<dataset>_*.csv): metrics, shap importances per run.
"""
import sys, json, warnings, time
import numpy as np, pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, recall_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 10


def load(name):
    if name == "telco":
        df = pd.read_csv("data/telco.csv")
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df = df.dropna(subset=["TotalCharges"]).drop(columns=["customerID"])
        y = (df.pop("Churn") == "Yes").astype(int)
        return df, y
    if name == "bank":
        df = pd.read_csv("data/bank.csv")
        df = df.drop(columns=[c for c in ["RowNumber", "CustomerId", "Surname"] if c in df])
        y = df.pop("Exited").astype(int)
        return df, y
    raise ValueError(name)


def encode(X):
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    Xo = pd.get_dummies(X, columns=cat, drop_first=False, dtype=float)
    groups = {}
    for col in Xo.columns:
        orig = next((c for c in sorted(cat, key=len, reverse=True) if col.startswith(c + "_")), col)
        groups.setdefault(orig, []).append(col)
    return Xo, groups


def make_models(s, pos_weight):
    return {
        "LR": LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=s),
        "RF": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                                     n_jobs=2, random_state=s),
        "XGB": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
                             n_jobs=2, random_state=s, verbosity=0),
        "LGBM": LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=pos_weight,
                               n_jobs=2, random_state=s, verbose=-1),
    }


def shap_values(name, model, Xtr, Xte):
    if name == "LR":
        ex = shap.LinearExplainer(model, Xtr)
        sv = ex.shap_values(Xte)
    else:
        ex = shap.TreeExplainer(model)
        sv = ex.shap_values(Xte)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv


def main(name):
    X, y = load(name)
    Xo, groups = encode(X)
    cols = list(Xo.columns)
    metrics, imps = [], []
    t0 = time.time()
    for s in range(N_SEEDS):
        Xtr, Xte, ytr, yte = train_test_split(Xo, y, test_size=0.2, stratify=y, random_state=s)
        sc = StandardScaler().fit(Xtr)
        Xtr_s = pd.DataFrame(sc.transform(Xtr), columns=cols, index=Xtr.index)
        Xte_s = pd.DataFrame(sc.transform(Xte), columns=cols, index=Xte.index)
        pw = (ytr == 0).sum() / (ytr == 1).sum()
        for mname, m in make_models(s, pw).items():
            lin = mname == "LR"
            A, B = (Xtr_s, Xte_s) if lin else (Xtr, Xte)
            m.fit(A, ytr)
            p = m.predict_proba(B)[:, 1]
            pred = (p >= 0.5).astype(int)
            metrics.append(dict(dataset=name, seed=s, model=mname, roc_auc=roc_auc_score(yte, p),
                                pr_auc=average_precision_score(yte, p), f1=f1_score(yte, pred),
                                recall=recall_score(yte, pred)))
            sv = shap_values(mname, m, A, B)
            sv_df = pd.DataFrame(sv, columns=cols)
            grp = {g: sv_df[c].sum(axis=1).abs().mean() for g, c in groups.items()}
            for g, v in grp.items():
                imps.append(dict(dataset=name, seed=s, model=mname, feature=g, mean_abs_shap=v))
        print(f"{name} seed {s} done  {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(metrics).to_csv(f"results/{name}_metrics.csv", index=False)
    pd.DataFrame(imps).to_csv(f"results/{name}_shap.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
