"""Pick a few test articles for the app. Chosen at random, not by whether the model is right."""
import pandas as pd

from src import config as cfg


def main():
    test = pd.read_csv(cfg.PROCESSED_DIR / "test.csv")
    fake = test[test["is_fake"] == 1]
    parts = [fake[fake["fake_type"] == t].sample(n, random_state=cfg.SEED)
             for t, n in [("Satire", 3), ("Clickbait", 1), ("Misleading", 2)]]
    parts.append(test[test["is_fake"] == 0].sample(6, random_state=cfg.SEED))
    pd.concat(parts).sample(frac=1, random_state=cfg.SEED)[["headline", "content", "is_fake", "fake_type"]] \
        .to_csv(cfg.REPORTS_DIR / "demo_examples.csv", index=False)


if __name__ == "__main__":
    main()
