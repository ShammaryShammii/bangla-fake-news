"""Step 2: train and tune all models. Uses ONLY the training and validation files."""
import json
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src import config as cfg
from src.models import NewsClassifier, make_vectorizer, raw_score


def oversampling_weights(y):
    """Random oversampling: draw fake articles again and again until both classes are equal.

    Instead of physically copying rows (which needs a lot of memory) we count how often each
    article was drawn and use the count as its weight. For these models that is equivalent.
    """
    rng = np.random.default_rng(cfg.SEED)
    fake = np.flatnonzero(y == 1)
    extra = rng.choice(fake, size=int((y == 0).sum() - len(fake)))
    return 1.0 + np.bincount(extra, minlength=len(y))


def build(key, p):
    """Create an untrained classifier from its hyperparameters."""
    if key == "logreg":
        return LogisticRegression(C=p["C"], max_iter=1000, random_state=cfg.SEED)
    if key == "nb":
        return MultinomialNB(alpha=p["alpha"])
    weight = "balanced" if p["imbalance"] == "class weights" else None
    if key == "svm":
        return LinearSVC(C=p["C"], class_weight=weight, random_state=cfg.SEED)
    if key == "lgbm":
        return make_pipeline(
            SelectKBest(chi2, k=20_000),       # keep the 20,000 most class-related features
            LGBMClassifier(n_estimators=p["trees"], num_leaves=p["leaves"], learning_rate=0.1,
                           colsample_bytree=0.3, class_weight=weight, random_state=cfg.SEED,
                           n_jobs=2, deterministic=True, force_row_wise=True, verbose=-1))
    raise ValueError(key)


# Every combination that is tried. "imbalance" = how the 40:1 imbalance is handled.
GRID = []
GRID += [("logreg", "word", {"C": 1.0, "imbalance": "none"})]        # baseline: default, untuned
GRID += [("nb", f, {"alpha": a, "imbalance": i})
         for f in ["word", "word+char"] for a in [0.01, 0.1, 1.0] for i in ["none", "oversampling"]]
GRID += [("svm", f, {"C": c, "imbalance": i})
         for f in ["word", "word+char"] for c in [0.1, 0.3, 1.0, 3.0]
         for i in ["none", "class weights", "oversampling"]]
GRID += [("lgbm", "word+char", {"trees": t, "leaves": l, "imbalance": i})
         for t, l in [(300, 15), (300, 31)] for i in ["none", "class weights"]]


def fit(key, params, X, y):
    if params["imbalance"] == "oversampling":
        return build(key, params).fit(X, y, sample_weight=oversampling_weights(y))
    return build(key, params).fit(X, y)


def main():
    train = pd.read_csv(cfg.PROCESSED_DIR / "train.csv")
    val = pd.read_csv(cfg.PROCESSED_DIR / "val.csv")
    y_train, y_val = train["is_fake"].to_numpy(), val["is_fake"].to_numpy()

    data = {}
    for kind in ["word", "word+char"]:
        t = time.time()
        vec = make_vectorizer(kind)
        X_train = vec.fit_transform(train["text"]).tocsr()     # vocabulary comes from TRAIN only
        data[kind] = (vec, X_train, vec.transform(val["text"]).tocsr())
        print(f"features '{kind}': {X_train.shape[1]:,} columns ({time.time() - t:.0f}s)", flush=True)

    log, best = [], {}
    del train
    for key, kind, params in GRID:
        t = time.time()
        vec, X_train, X_val = data[kind]
        model = NewsClassifier(key, kind, params, vec, fit(key, params, X_train, y_train))
        scores = raw_score(model.clf, X_val)
        prob = model.calibrate(scores, y_val).proba_from_scores(scores)
        row = {"model": key, "features": kind, **params,
               "val_macro_f1": f1_score(y_val, prob >= 0.5, average="macro"),
               "val_fake_f1": f1_score(y_val, prob >= 0.5),
               "val_pr_auc": average_precision_score(y_val, prob), "seconds": round(time.time() - t, 1)}
        log.append(row)
        print(f"{key:7s}{kind:10s}{str(params):62s}macro-F1={row['val_macro_f1']:.4f} "
              f"fake-F1={row['val_fake_f1']:.4f} PR-AUC={row['val_pr_auc']:.4f} {row['seconds']}s", flush=True)
        rank = (row["val_macro_f1"], row["val_pr_auc"])
        if key not in best or rank > best[key][0]:
            best[key] = (rank, model)

    cfg.MODELS_DIR.mkdir(exist_ok=True)
    cfg.REPORTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(log).to_csv(cfg.REPORTS_DIR / "tuning_log.csv", index=False)
    for key, (_, model) in best.items():
        joblib.dump(model, cfg.MODELS_DIR / f"{key}.joblib", compress=3)
    final = max(best, key=lambda k: best[k][0])
    joblib.dump(best[final][1], cfg.MODELS_DIR / "final_model.joblib", compress=3)
    (cfg.MODELS_DIR / "selection.json").write_text(json.dumps({
        "final_model": final, "chosen_by": "highest macro F1 on the validation set",
        "models": {k: {"features": m.features, "params": m.params, "val_macro_f1": r[0], "val_pr_auc": r[1]}
                   for k, (r, m) in best.items()}}, indent=2))
    print("\nFinal model (chosen on validation data):", final, best[final][1].params)


if __name__ == "__main__":
    main()
