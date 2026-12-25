"""Step 4: harder checks of the final model. They change nothing about it.

A. Unseen website: hide ALL articles of one fake-news site from training, then test on that
   site. If the score collapses, the model mostly knew the site, not fake news in general.
B. Effect of cleaning: train on lightly cleaned text that still holds site names and English
   letters, to see how much of a score would come from such giveaways.
"""
import json

import pandas as pd

from src import config as cfg
from src.evaluate import metrics
from src.models import NewsClassifier, make_vectorizer, raw_score
from src.train import fit

SITES = ["channeldhaka.news", "earki.com", "motikontho.wordpress.com", "bengalbeats.com"]


def train_like_final(sel, vec, train_text, y_train, val_text, y_val):
    X = vec.fit_transform(train_text).tocsr()
    model = NewsClassifier(sel["key"], sel["features"], sel["params"], vec,
                           fit(sel["key"], sel["params"], X, y_train))
    return model.calibrate(raw_score(model.clf, vec.transform(val_text)), y_val)


def main():
    train, val, test = [pd.read_csv(cfg.PROCESSED_DIR / f"{n}.csv") for n in ["train", "val", "test"]]
    info = json.loads((cfg.MODELS_DIR / "selection.json").read_text())
    sel = {"key": info["final_model"], **info["models"][info["final_model"]]}
    seen = pd.read_csv(cfg.REPORTS_DIR / "test_predictions.csv")
    out = {"unseen_site": {}}

    for site in SITES:
        tr, va = train[train["domain"] != site], val[val["domain"] != site]
        model = train_like_final(sel, make_vectorizer(sel["features"]), tr["text"], tr["is_fake"].to_numpy(),
                                 va["text"], va["is_fake"].to_numpy())
        # No article of this site was used, so all of them can serve as test articles.
        hidden = pd.concat([d[d["domain"] == site] for d in (train, val, test)])
        p = model.prob_fake(hidden["text"])
        same_test = model.prob_fake(test.loc[test["domain"] == site, "text"])
        known = seen[seen["domain"] == site]
        real = test[test["is_fake"] == 0]
        out["unseen_site"][site] = {
            "articles": len(hidden), "found_when_unseen": float((p >= 0.5).mean()),
            "test_articles": len(known),
            "test_found_when_unseen": float((same_test >= 0.5).mean()),
            "test_found_when_seen": float((known["prob_fake"] >= 0.5).mean()),
            "false_alarm_rate": float((model.prob_fake(real["text"]) >= 0.5).mean())}
        print(site, out["unseen_site"][site], flush=True)

    def raw(d):
        return (d["headline"].fillna("") + " " + d["content"].fillna("")).map(
            lambda t: " ".join(t.split()[:cfg.MAX_WORDS]))

    if sel["features"] == "word+char":
        model = train_like_final(sel, make_vectorizer("word+char"), raw(train), train["is_fake"].to_numpy(),
                                 raw(val), val["is_fake"].to_numpy())
        out["without_cleaning"] = metrics(test["is_fake"].to_numpy(), model.prob_fake(raw(test)))
        print("without cleaning", out["without_cleaning"])
    (cfg.REPORTS_DIR / "robustness.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
