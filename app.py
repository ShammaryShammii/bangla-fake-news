"""Bangla Fake News Detection - web app.   Start with:  streamlit run app.py

The app only LOADS the saved model (models/final_model.joblib). It never trains.
"""
import json

import altair as alt
import pandas as pd
import streamlit as st

from src import config as cfg
from src.predictor import Predictor

SHORT_TEXT = 50      # below this many Bangla words predictions are clearly less reliable
FAKE, REAL = "#dc3c3d", "#257de0"

st.set_page_config(page_title="Bangla Fake News Detection", page_icon="📰", layout="centered")


def percent(p):
    """Never claim 0% or 100%: the model is not that certain of anything."""
    return "> 99%" if p > 0.99 else "< 1%" if p < 0.01 else f"{p:.0%}"


@st.cache_resource(show_spinner="Loading the saved model ...")
def get_predictor():
    return Predictor()


@st.cache_data
def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def read_csv(path):
    return pd.read_csv(path)


def word_chart(df, value, title, colors, names):
    """Horizontal bars, one per word: blue = towards authentic, red = towards fake."""
    return (alt.Chart(df).mark_bar(size=14, cornerRadiusEnd=4).encode(
        x=alt.X(f"{value}:Q", title=title),
        y=alt.Y("word:N", sort=alt.EncodingSortField(value, order="descending"), title=None,
                axis=alt.Axis(labelFontSize=14, labelLimit=220, labelOverlap=False)),
        color=alt.Color("direction:N", title=None, scale=alt.Scale(domain=names, range=colors),
                        legend=alt.Legend(orient="top")),
        tooltip=["word", "direction", alt.Tooltip(f"{value}:Q", format=".3f")],
    ).properties(height=26 * len(df) + 40))


def home():
    st.title("Bangla Fake News Detection Using Machine Learning")
    st.write("Paste a Bangla news article and see whether its writing looks more like fake or "
             "authentic news, how confident the model is, and which words led to that answer.")
    m = read_json(cfg.METRICS_FILE)
    best = m["models"][m["final_model"]]
    a, b, c = st.columns(3)
    a.metric("Macro F1 on unseen test news", f"{best['macro_f1']:.3f}")
    b.metric("Fake news found (recall)", f"{best['fake_recall']:.0%}")
    c.metric("FAKE labels that are correct", f"{best['fake_precision']:.0%}")

    st.subheader("How it works")
    st.markdown(
        "1. **Clean** the text: keep only Bangla words; remove links, digits and names of websites.\n"
        "2. **Turn words into numbers** with TF-IDF, which gives rare, telling words a higher weight.\n"
        f"3. **Classify** with the saved {cfg.MODEL_NAMES[m['final_model']]} model, the best of four we trained "
        "on the BanFakeNews dataset.\n"
        "4. **Explain** the answer by showing the words that influenced it most.")
    st.info("The model judges **writing style**, not facts. It cannot check whether an event really "
            "happened, so please confirm important news with a trusted source.")


def detect():
    st.title("Check a news article")
    examples_file = cfg.REPORTS_DIR / "demo_examples.csv"
    if examples_file.exists():
        ex = read_csv(examples_file)
        pick = st.selectbox("Try an article from the test set (never used in training)",
                            range(len(ex)), index=None, placeholder="Choose an example, or paste your own below",
                            format_func=lambda i: ex.loc[i, "headline"][:80])
        if pick is not None and st.session_state.get("last_pick") != pick:
            st.session_state["news"] = f"{ex.loc[pick, 'headline']}\n{ex.loc[pick, 'content']}"
            st.session_state["last_pick"] = pick
            st.session_state.pop("result", None)
    else:
        ex, pick = None, None

    text = st.text_area("Bangla news text", key="news", height=240,
                        placeholder="এখানে শিরোনাম ও পুরো সংবাদটি পেস্ট করুন")
    if st.button("Predict", type="primary"):
        st.session_state["result"] = (text, get_predictor().predict(text))
    if "result" not in st.session_state:
        return
    used_text, r = st.session_state["result"]
    if used_text != text:
        st.caption("The text has changed. Press Predict again.")
        return
    if r is None:
        st.warning("No Bangla words found. Please paste news written in Bangla.")
        return

    (st.error if r["is_fake"] else st.success)(f"### {r['label']}", icon="🚨" if r["is_fake"] else "✅")
    a, b = st.columns(2)
    a.metric("Confidence in this answer", percent(r["confidence"]))
    b.metric("Estimated probability of fake", percent(r["prob_fake"]))
    st.progress(r["prob_fake"])
    st.caption("50% or more is labelled FAKE NEWS. In the dataset only about 2 in 100 articles are fake, "
               "so the probability is usually low unless the text clearly resembles known fake news.")
    if r["n_words"] < SHORT_TEXT:
        st.warning(f"Only {r['n_words']} Bangla words were found. The model learned from full articles and "
                   "misses many fakes in short texts, so treat this answer as a rough guess.")
    if pick is not None and text.startswith(str(ex.loc[pick, "headline"])):
        st.caption(f"Label of this example in the dataset: **{'Fake' if ex.loc[pick, 'is_fake'] else 'Authentic'}**")

    st.subheader("Which words influenced this answer?")
    with st.spinner("Checking each word ..."):
        effects = get_predictor().explain(r["clean"])
    if effects.empty:
        st.write("None of these words are known to the model.")
        return
    st.altair_chart(word_chart(effects, "effect", "Effect on the fake score", [REAL, FAKE],
                               ["Towards authentic", "Towards fake"]), width="stretch")
    st.caption("Each word was removed in turn and the score measured again. A longer bar means removing "
               "that word changed the score more.")


def explanation():
    st.title("What the model learned")
    path = cfg.REPORTS_DIR / "top_words.csv"
    if path.exists():
        st.write("Words with the strongest weights in the final model, across all training articles.")
        words = read_csv(path)
        for tab, side, color in zip(st.tabs(["Points to fake", "Points to authentic"]),
                                    ["Fake", "Authentic"], [FAKE, REAL]):
            df = words[words["direction"] == side].copy()
            df["strength"] = df["weight"].abs()
            tab.altair_chart(word_chart(df, "strength", "Weight", [color], [side]), width="stretch")
        st.info("Many of these are small everyday words, not topics. Newspapers follow a house style "
                "(for example সঙ্গে, মতো, ওপর) while satire and gossip sites often write সাথে, মত, উপর. "
                "The model is therefore mostly recognising **style**.")
    rob = cfg.REPORTS_DIR / "robustness.json"
    if rob.exists():
        st.subheader("Does it work on a website it has never seen?")
        st.write("We hid every article of one fake-news site from training and then tested on that site.")
        sites = read_json(rob)["unseen_site"]
        st.dataframe(pd.DataFrame([{"Website": s, "Test articles": v["test_articles"],
                                    "Found, site known": f"{v['test_found_when_seen']:.0%}",
                                    "Found, site hidden": f"{v['test_found_when_unseen']:.0%}"}
                                   for s, v in sites.items()]), hide_index=True, width="stretch")
        st.caption("The drop shows the main limitation: fake news from a new source is much harder to catch.")


def performance():
    st.title("Model performance")
    m = read_json(cfg.METRICS_FILE)
    st.write(f"All numbers come from the same {m['test_rows']:,} test articles ({m['test_fake']} fake), "
             "which were never used for training or tuning.")
    rows = [{"Model": cfg.MODEL_NAMES[k], "Accuracy": v["accuracy"], "Precision": v["macro_precision"],
             "Recall": v["macro_recall"], "Macro F1": v["macro_f1"], "Fake prec.": v["fake_precision"],
             "Fake rec.": v["fake_recall"], "Fake F1": v["fake_f1"]} for k, v in m["models"].items()]
    rows = sorted(rows, key=lambda r: -r["Macro F1"])
    st.dataframe(pd.DataFrame(rows).style.format(precision=3), hide_index=True, width="stretch")
    st.caption("Precision and Recall are macro averages over both classes. The last three columns are for fake news only.")
    st.warning(f"Why not just accuracy? Always answering \"authentic\" already gives "
               f"{m['always_authentic']['accuracy']:.1%} accuracy while finding no fake news at all "
               f"(macro F1 {m['always_authentic']['macro_f1']:.3f}). Macro F1 counts both classes equally.")
    for name, title, note in [
        ("model_comparison.png", "Comparison", "Lines show the 95% range from 1,000 resamples of the test set."),
        ("confusion_matrices.png", "Confusion matrices", "Rows are the true label, columns the predicted label."),
        ("precision_recall.png", "Precision and recall", "Curves closer to the top right corner are better.")]:
        if (cfg.FIGURES_DIR / name).exists():
            st.subheader(title)
            st.image(str(cfg.FIGURES_DIR / name))
            st.caption(note)
    st.subheader("Which kinds of fake news are found?")
    st.dataframe(pd.DataFrame([{"Type": t, "Test articles": v["total"], "Correct": v["correct"],
                                "Share correct": f"{v['correct'] / v['total']:.0%}"}
                               for t, v in m["final_by_type"].items()]), hide_index=True, width="stretch")


if not (cfg.MODELS_DIR / "final_model.joblib").exists() or not cfg.METRICS_FILE.exists():
    st.error("No saved model found. Run `python run_pipeline.py` once to train it (see README).")
    st.stop()

PAGES = {"Home": home, "News detection": detect, "Model explanation": explanation, "Model performance": performance}
choice = st.sidebar.radio("Menu", list(PAGES))
st.sidebar.caption("CSE 466 Python Project · Group 17 · East Delta University")
PAGES[choice]()
