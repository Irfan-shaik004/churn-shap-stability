"""Stability analysis + figures from results/<dataset>_{metrics,shap}.csv."""
import sys, itertools, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TOPK = 5
CORE_FRAC = 0.9


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def main(name):
    m = pd.read_csv(f"results/{name}_metrics.csv")
    s = pd.read_csv(f"results/{name}_shap.csv")
    models = list(m.model.unique())
    seeds = sorted(m.seed.unique())

    # --- RQ1: performance (mean +- std over seeds)
    perf = m.groupby("model")[["roc_auc", "pr_auc", "f1", "recall"]].agg(["mean", "std"]).round(3)
    perf.to_csv(f"results/{name}_perf_table.csv")

    # importance matrices: run x feature
    piv = s.pivot_table(index=["model", "seed"], columns="feature", values="mean_abs_shap")
    # normalise each run to sum 1 (share of total attribution)
    share = piv.div(piv.sum(axis=1), axis=0)
    feats = list(share.columns)
    ranks = share.rank(axis=1, ascending=False)

    def stats(pairs):
        rho, tau, jac = [], [], []
        for a, b in pairs:
            rho.append(spearmanr(share.loc[a], share.loc[b]).correlation)
            tau.append(kendalltau(share.loc[a], share.loc[b]).correlation)
            ta = share.loc[a].nlargest(TOPK).index
            tb = share.loc[b].nlargest(TOPK).index
            jac.append(jaccard(ta, tb))
        return dict(spearman=np.mean(rho), spearman_sd=np.std(rho), kendall=np.mean(tau),
                    top5_jaccard=np.mean(jac), top5_jaccard_sd=np.std(jac), n_pairs=len(pairs))

    # --- RQ2: within-model across seeds
    within = {}
    for mod in models:
        pairs = [((mod, a), (mod, b)) for a, b in itertools.combinations(seeds, 2)]
        within[mod] = stats(pairs)
    # --- RQ3a: cross-model, same seed
    cross = {}
    for ma, mb in itertools.combinations(models, 2):
        pairs = [((ma, sd), (mb, sd)) for sd in seeds]
        cross[f"{ma}-{mb}"] = stats(pairs)
    cross_all = stats([((ma, sd), (mb, sd)) for ma, mb in itertools.combinations(models, 2) for sd in seeds])
    within_all = stats([((mod, a), (mod, b)) for mod in models for a, b in itertools.combinations(seeds, 2)])

    pd.DataFrame(within).T.round(3).to_csv(f"results/{name}_within_model_stability.csv")
    pd.DataFrame(cross).T.round(3).to_csv(f"results/{name}_cross_model_agreement.csv")

    # --- stable core: top-k in >= CORE_FRAC of all runs; plus per-model
    topk_hits = pd.DataFrame({f: (ranks[f] <= TOPK) for f in feats})
    freq = topk_hits.mean().sort_values(ascending=False)
    core = freq[freq >= CORE_FRAC].index.tolist()
    freq.round(3).to_csv(f"results/{name}_topk_frequency.csv", header=["topk_frequency"])

    # bootstrap CI of mean rank over runs
    rng = np.random.default_rng(0)
    rk = ranks.values
    boots = np.array([rk[rng.integers(0, len(rk), len(rk))].mean(axis=0) for _ in range(2000)])
    ci = pd.DataFrame({"mean_rank": rk.mean(axis=0), "lo": np.percentile(boots, 2.5, axis=0),
                       "hi": np.percentile(boots, 97.5, axis=0)}, index=feats).sort_values("mean_rank")
    ci.round(2).to_csv(f"results/{name}_rank_ci.csv")

    summary = dict(dataset=name, n_runs=len(ranks), core=core, within_all=within_all, cross_all=cross_all)
    json.dump(summary, open(f"results/{name}_summary.json", "w"), indent=1, default=float)

    # --- figures
    top = ci.index[:10]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(ci.loc[top, "mean_rank"], range(len(top)),
                xerr=[ci.loc[top, "mean_rank"] - ci.loc[top, "lo"], ci.loc[top, "hi"] - ci.loc[top, "mean_rank"]],
                fmt="o", color="#1f4e79", capsize=3)
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top); ax.invert_yaxis()
    ax.set_xlabel("Mean SHAP rank (95% bootstrap CI over runs)")
    ax.set_title(f"{name.capitalize()}: top-10 features by rank")
    fig.tight_layout(); fig.savefig(f"figures/{name}_rank_ci.pdf"); plt.close(fig)

    # cross-model share heatmap (mean share per model)
    msh = share.groupby(level=0).mean().T.loc[top]
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(msh.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(msh.columns))); ax.set_xticklabels(msh.columns)
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top)
    for i in range(msh.shape[0]):
        for j in range(msh.shape[1]):
            ax.text(j, i, f"{msh.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label="Share of total |SHAP|")
    ax.set_title(f"{name.capitalize()}: attribution share by model")
    fig.tight_layout(); fig.savefig(f"figures/{name}_share_heatmap.pdf"); plt.close(fig)

    print(perf.to_string()); print(); print("within:", json.dumps(within_all, default=float))
    print("cross :", json.dumps(cross_all, default=float)); print("core:", core)
    print(freq.head(8).round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
