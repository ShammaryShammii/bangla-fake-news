"""Loads the saved model and explains single predictions. Used by the app; never trains."""
import joblib
import numpy as np
import pandas as pd

from src import config as cfg
from src.models import raw_score
from src.text import combine


class Predictor:
    def __init__(self, path=None):
        self.model = joblib.load(path or cfg.MODELS_DIR / "final_model.joblib")

    def predict(self, text, headline=""):
        clean = combine(headline, text)
        if not clean:
            return None
        p = float(self.model.prob_fake([clean])[0])
        is_fake = p >= 0.5
        return {"label": "FAKE NEWS" if is_fake else "AUTHENTIC NEWS", "is_fake": is_fake,
                "prob_fake": p, "confidence": p if is_fake else 1 - p,
                "clean": clean, "n_words": len(clean.split())}

    def explain(self, clean, top=15):
        """Remove each word in turn and see how far the model's score moves.

        Positive effect: the word pushed the text towards FAKE. Negative: towards AUTHENTIC.
        This works for any model and is easy to check by hand.
        """
        words = clean.split()
        unique = list(dict.fromkeys(words))
        texts = [clean] + [" ".join(w for w in words if w != u) for u in unique]
        s = raw_score(self.model.clf, self.model.vectorizer.transform(texts))
        effect = (s[0] - s[1:]) / self.model.std
        df = pd.DataFrame({"word": unique, "effect": effect})
        df = df[np.abs(df["effect"]) > 1e-6]
        df = df.reindex(df["effect"].abs().sort_values(ascending=False).index).head(top)
        df["direction"] = np.where(df["effect"] > 0, "Towards fake", "Towards authentic")
        return df.reset_index(drop=True)
