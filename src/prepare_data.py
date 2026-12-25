"""Step 1: raw CSV files -> cleaned, de-duplicated train / validation / test files."""
import json

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split

from src import config as cfg
from src.text import combine, letters_only


def load_raw():
    """Read the raw files and check that they look the way we expect."""
    frames = []
    for name, expected_label in [(cfg.AUTHENTIC_FILE, 1), (cfg.FAKE_FILE, 0)]:
        path = cfg.RAW_DIR / name
        if not path.exists():
            raise SystemExit(f"Missing {path}\nDownload the dataset first: see data/README.md")
        df = pd.read_csv(path)
        missing = set(cfg.REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise SystemExit(f"{name} has no column(s) {sorted(missing)}; found {list(df.columns)}")
        # Correct data types: labels must be numbers, text must be text.
        df["label"] = pd.to_numeric(df["label"], errors="coerce")
        wrong = int((df["label"] != expected_label).sum())
        if wrong:
            print(f"  {name}: dropped {wrong} rows with a missing or wrong label")
            df = df[df["label"] == expected_label]
        frames.append(df[cfg.REQUIRED_COLUMNS])
    df = pd.concat(frames, ignore_index=True)
    for col in ["headline", "content", "domain", "category"]:
        df[col] = df[col].fillna("").astype(str).str.strip()
    df["domain"] = df["domain"].str.lower()
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed", utc=True)
    df["is_fake"] = (df["label"] == 0).astype(int)

    # Type of fake news (Satire / Clickbaits / Fake): used for stratifying and for
    # error analysis only. It is never shown to a model.
    df["fake_type"] = np.where(df["is_fake"] == 1, "Unknown", "Authentic")
    path = cfg.RAW_DIR / cfg.LABELED_FAKE_FILE
    if path.exists():
        labeled = pd.read_csv(path).drop_duplicates("content").set_index("content")["F-type"]
        fake = df["is_fake"] == 1
        df.loc[fake, "fake_type"] = df.loc[fake, "content"].map(
            {str(k).strip(): v for k, v in labeled.items()}).fillna("Unknown")
        df["fake_type"] = df["fake_type"].replace({"Fake": "Misleading", "Clickbaits": "Clickbait"})
    return df


def group_near_copies(df):
    """Give near-identical articles the same group number.

    Two articles share a group if they have the same headline or the same first 100
    letters. A group is later placed entirely in ONE split, so the test set never
    contains a near-copy of a training article (that would be data leakage).
    """
    n = len(df)
    rows, cols = [np.arange(n)], [np.arange(n)]
    for key in [df["content"].map(letters_only).str[:100], df["headline"].map(letters_only)]:
        key = key.reset_index(drop=True)
        key = key[key.str.len() > 0]
        first = key.groupby(key).transform(lambda s: s.index[0])
        rows.append(key.index.to_numpy())
        cols.append(first.to_numpy())
    r, c = np.concatenate(rows), np.concatenate(cols)
    return connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)[1]


def split(df):
    """70/15/15 split of whole groups, keeping the fake/authentic ratio in each part."""
    # One label per group. A group holding any fake article counts as fake.
    groups = df.groupby("group")["fake_type"].agg(
        lambda s: next((t for t in s if t != "Authentic"), "Authentic"))
    train, rest = train_test_split(groups.index.to_numpy(), test_size=cfg.VAL_SIZE + cfg.TEST_SIZE,
                                   stratify=groups, random_state=cfg.SEED)
    val, test = train_test_split(rest, test_size=cfg.TEST_SIZE / (cfg.VAL_SIZE + cfg.TEST_SIZE),
                                 stratify=groups.loc[rest], random_state=cfg.SEED)
    return {name: df[df["group"].isin(set(ids))].reset_index(drop=True)
            for name, ids in [("train", train), ("val", val), ("test", test)]}


def main():
    print("Loading raw files ...")
    df = load_raw()
    stats = {"raw_rows": len(df), "raw_fake": int(df["is_fake"].sum())}

    print("Cleaning Bangla text ...")
    df["text"] = [combine(h, c) for h, c in zip(df["headline"], df["content"])]
    too_short = df["content"].map(lambda t: len(t.split())) < cfg.MIN_WORDS
    too_short |= df["text"].map(lambda t: len(t.split())) < cfg.MIN_WORDS
    stats["dropped_empty_or_too_short"] = int(too_short.sum())
    df = df[~too_short]

    key = df["content"].map(letters_only)
    same = key.duplicated()
    stats["dropped_duplicates"] = int(same.sum())
    stats["dropped_duplicates_fake"] = int(df.loc[same, "is_fake"].sum())
    df = df[~same].reset_index(drop=True)

    df["group"] = group_near_copies(df)
    stats["clean_rows"], stats["clean_fake"] = len(df), int(df["is_fake"].sum())
    stats["near_copy_groups"] = int((df["group"].value_counts() > 1).sum())

    parts = split(df)
    seen = [set(p["group"]) for p in parts.values()]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2]), "leakage between splits"
    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    stats["splits"] = {}
    for name, part in parts.items():
        part.drop(columns="label").to_csv(cfg.PROCESSED_DIR / f"{name}.csv", index=False)
        stats["splits"][name] = {"rows": len(part), "fake": int(part["is_fake"].sum()),
                                 "types": part["fake_type"].value_counts().to_dict()}
    cfg.REPORTS_DIR.mkdir(exist_ok=True)
    (cfg.REPORTS_DIR / "data_summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
