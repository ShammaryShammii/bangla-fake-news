"""Run with: python -m pytest -q"""
import pandas as pd
import pytest

from src import config as cfg
from src.models import make_vectorizer
from src.predictor import Predictor
from src.prepare_data import group_near_copies
from src.text import clean_text, letters_only


def test_cleaning_keeps_bangla_and_removes_giveaways():
    out = clean_text("নিজস্ব মতিবেদক ঢাকায় <b>বৃষ্টি</b> https://a.com ১২৩ ABC, ২ অক্টোবর! দৈনিক মতিকণ্ঠ")
    assert out == clean_text("ঢাকায় বৃষ্টি")


def test_two_encodings_of_the_same_letter_become_equal():
    assert clean_text("সময\u09bc") == clean_text("সম\u09df")


def test_tokenizer_keeps_whole_bangla_words():
    vec = make_vectorizer("word").set_params(min_df=1).fit(["বাংলাদেশের সংবাদ"])
    assert set(vec.get_feature_names_out()) == {"বাংলাদেশের", "সংবাদ"}


def test_near_copies_share_a_group():
    df = pd.DataFrame({"headline": ["ক খ", "গ ঘ", "চ ছ"], "content": ["আজ" * 80 + "এক", "আজ" * 80 + "দুই", "অন্য খবর"]})
    g = group_near_copies(df)
    assert g[0] == g[1] != g[2]


@pytest.mark.skipif(not (cfg.PROCESSED_DIR / "test.csv").exists(), reason="dataset not prepared")
def test_no_leakage_between_splits():
    parts = [pd.read_csv(cfg.PROCESSED_DIR / f"{n}.csv", usecols=["group", "content"]) for n in ["train", "val", "test"]]
    for i in range(3):
        for j in range(i):
            assert not set(parts[i]["group"]) & set(parts[j]["group"])
            assert not set(parts[i]["content"].map(letters_only)) & set(parts[j]["content"].map(letters_only))


def test_saved_model_predicts_and_explains():
    p = Predictor()
    r = p.predict("প্রধানমন্ত্রী বুধবার সচিবালয়ে এক বৈঠকে এ কথা বলেন")
    assert 0 <= r["prob_fake"] <= 1 and r["confidence"] >= 0.5
    assert len(p.explain(r["clean"])) > 0
    assert p.predict("only English 123") is None
