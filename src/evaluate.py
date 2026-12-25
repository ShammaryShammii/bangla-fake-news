"""Step 3: score the saved models ONCE on the test set. Nothing is chosen here."""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)

from src import config as cfg
from src.text import combine

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"logreg": "#257de0", "nb": "#f47230", "svm": "#00b894", "lgbm": "#6a4ce2"}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 160, "savefig.bbox": "tight"})


def metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred),
            "macro_precision": precision_score(y, pred, average="macro", zero_division=0),
            "macro_recall": recall_score(y, pred, average="macro", zero_division=0),
            "macro_f1": f1_score(y, pred, average="macro"),
            "fake_precision": precision_score(y, pred, zero_division=0),
            "fake_recall": recall_score(y, pred, zero_division=0),
            "fake_f1": f1_score(y, pred, zero_division=0),
            "pr_auc": average_precision_score(y, prob),
            "confusion": confusion_matrix(y, pred).tolist()}     # rows: true, columns: predicted


def bootstrap_interval(y, prob, rounds=1000):
    """95% interval for macro F1 and fake F1: how much would the score move with another test set?"""
    rng = np.random.default_rng(cfg.SEED)
    pred = (prob >= 0.5).astype(int)
    out = []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        out.append((f1_score(y[i], pred[i], average="macro"), f1_score(y[i], pred[i])))
    low, high = np.percentile(out, [2.5, 97.5], axis=0)
    return {"macro_f1_ci": [low[0], high[0]], "fake_f1_ci": [low[1], high[1]]}


def plot_confusions(results):
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 6.4))
    for ax, (key, r) in zip(axes.flat, results.items()):
        cm = np.array(r["confusion"])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n{share[i, j]:.1%}", ha="center", va="center",
                        color="white" if share[i, j] > 0.5 else INK)
        ax.set_xticks([0, 1], ["Authentic", "Fake"])
        ax.set_yticks([0, 1], ["Authentic", "Fake"], rotation=90, va="center")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(cfg.MODEL_NAMES[key], fontsize=10, color=INK)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "confusion_matrices.png")
    plt.close(fig)


def plot_comparison(results):
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
    keys = sorted(results, key=lambda k: results[k]["macro_f1"])
    for ax, m, title in zip(axes, ["macro_f1", "fake_f1"], ["Macro F1", "F1 on fake news"]):
        vals = [results[k][m] for k in keys]
        ci = np.array([results[k][m + "_ci"] for k in keys])
        ax.barh([cfg.MODEL_NAMES[k] for k in keys], vals, height=0.5, color="#257de0")
        ax.errorbar(vals, range(len(keys)), xerr=[vals - ci[:, 0], ci[:, 1] - vals], fmt="none",
                    ecolor=MUTED, elinewidth=1.2, capsize=3)
        for i, v in enumerate(vals):
            ax.text(ci[i, 1] + 0.015, i, f"{v:.3f}", va="center", color=INK)
        ax.set_xlim(0, 1.1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.tick_params(length=0)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "model_comparison.png")
    plt.close(fig)


def plot_pr(y, probs):
    fig, ax = plt.subplots(figsize=(5.4, 4))
    for key, prob in probs.items():
        p, r, _ = precision_recall_curve(y, prob)
        ax.plot(r, p, color=COLORS[key], lw=2, label=cfg.MODEL_NAMES[key])
    ax.axhline(y.mean(), color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(0.01, y.mean() + 0.02, f"Random guessing {y.mean():.3f}", color=MUTED, fontsize=9)
    ax.set(xlabel="Recall (share of fake news found)", ylabel="Precision (share of alarms that are right)",
           xlim=(0, 1.01), ylim=(0, 1.03))
    ax.grid(True, color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 0.08))
    fig.savefig(cfg.FIGURES_DIR / "precision_recall.png")
    plt.close(fig)


def top_words(model, n=20):
    """Global explanation: whole words with the largest weights in the final model."""
    names = model.vectorizer.get_feature_names_out()
    if hasattr(model.clf, "coef_"):
        weights = model.clf.coef_[0]
    elif hasattr(model.clf, "feature_log_prob_"):
        weights = model.clf.feature_log_prob_[1] - model.clf.feature_log_prob_[0]
    else:
        return None        # tree models have no sign per word; the app still explains each prediction
    words = pd.DataFrame({"word": names, "weight": weights})
    words = words[~words["word"].str.startswith("char__")]
    words["word"] = words["word"].str.replace("word__", "", regex=False)
    words = words.sort_values("weight")
    return pd.concat([words.tail(n)[::-1].assign(direction="Fake"),
                      words.head(n).assign(direction="Authentic")])


def main():
    test = pd.read_csv(cfg.PROCESSED_DIR / "test.csv")
    y = test["is_fake"].to_numpy()
    cfg.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    selection = json.loads((cfg.MODELS_DIR / "selection.json").read_text())
    results, probs = {}, {}
    for key in cfg.MODEL_NAMES:
        model = joblib.load(cfg.MODELS_DIR / f"{key}.joblib")
        probs[key] = model.prob_fake(test["text"])
        results[key] = {**metrics(y, probs[key]), **bootstrap_interval(y, probs[key]),
                        "features": model.features, "params": model.params}
        r = results[key]
        print(f"{cfg.MODEL_NAMES[key]:32s} acc={r['accuracy']:.4f} macroP={r['macro_precision']:.4f} "
              f"macroR={r['macro_recall']:.4f} macroF1={r['macro_f1']:.4f} | fake P={r['fake_precision']:.4f} "
              f"R={r['fake_recall']:.4f} F1={r['fake_f1']:.4f} {r['confusion']}")

    final = selection["final_model"]
    pred = probs[final] >= 0.5
    by_type = {t: {"total": int(m.sum()), "correct": int((pred[m] == (t != "Authentic")).sum())}
               for t in test["fake_type"].unique() for m in [(test["fake_type"] == t).to_numpy()]}
    model = joblib.load(cfg.MODELS_DIR / "final_model.joblib")
    headline_prob = model.prob_fake([combine(h, "") for h in test["headline"]])
    majority = metrics(y, np.zeros(len(y)))
    report = {"final_model": final, "test_rows": len(y), "test_fake": int(y.sum()), "models": results,
              "always_authentic": {k: majority[k] for k in ["accuracy", "macro_f1", "fake_f1"]},
              "final_by_type": by_type, "final_headline_only": metrics(y, headline_prob)}
    cfg.METRICS_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    test.assign(prob_fake=probs[final])[["articleID", "domain", "headline", "fake_type", "is_fake", "prob_fake"]] \
        .to_csv(cfg.REPORTS_DIR / "test_predictions.csv", index=False)
    words = top_words(model)
    if words is not None:
        words.to_csv(cfg.REPORTS_DIR / "top_words.csv", index=False)
    plot_confusions(results)
    plot_comparison(results)
    plot_pr(y, probs)
    print("By type:", by_type)
    print("Headline only:", {k: v for k, v in report["final_headline_only"].items()})


if __name__ == "__main__":
    main()
