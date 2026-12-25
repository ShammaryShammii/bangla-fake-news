# Bangla Fake News Detection Using Machine Learning

A web application that reads a Bangla news article, predicts **FAKE NEWS** or **AUTHENTIC NEWS** with a
confidence value, and shows the words that influenced the answer.

CSE 466 Python Project, Group 17, East Delta University: Al Noor Shammary, Jannatul Saima.

## Run the app

You need Python 3.11, 3.12 or 3.13. Open a terminal in this folder.

**First time only** (installs the exact library versions):

```bash
python -m venv venv
venv\Scripts\activate           # Windows
source venv/bin/activate        # macOS / Linux
pip install -r requirements.txt
```

**Start the app (one command):**

```bash
streamlit run app.py
```

It opens at http://localhost:8501. The trained model is already in `models/`, so nothing is trained and the
dataset is not needed.

## Results

All models were scored on the same 7,403 test articles (184 fake).

| Model | Accuracy | Precision (macro) | Recall (macro) | Macro F1 | F1 on fake news |
|---|---|---|---|---|---|
| **Linear SVM (final model)** | 0.992 | 0.958 | 0.861 | **0.903** | 0.811 |
| LightGBM | 0.986 | 0.897 | 0.789 | 0.834 | 0.675 |
| Logistic Regression (baseline) | 0.985 | 0.897 | 0.770 | 0.821 | 0.649 |
| Multinomial Naive Bayes | 0.983 | 0.867 | 0.732 | 0.783 | 0.575 |

Always answering "authentic" gives 0.975 accuracy but a macro F1 of only 0.494, which is why we compare macro F1.

**Know the limits.** The model recognises writing style; it does not check facts. When we hid one satire site
(motikontho) from training, the share of its articles detected fell from 87% to 3%. See `reports/robustness.json`.

## Retrain everything

1. Put the dataset files into `data/raw/` ([instructions](data/README.md)).
2. Run `python run_pipeline.py`. It took about 25 minutes on 2 CPU cores and needs about 4 GB of free memory.

All random seeds are fixed (`SEED = 42` in `src/config.py`). On macOS, LightGBM may also need `brew install libomp`
for retraining; the app does not need it.

Run the tests with `python -m pytest -q`.

## Project structure

```
app.py                 Streamlit application (loads the saved model only)
run_pipeline.py        runs all steps below in order
src/config.py          all settings: seed, split sizes, file names
src/text.py            Bangla text cleaning, shared by training and app
src/prepare_data.py    1. load, clean, remove duplicates, split 70/15/15
src/train.py           2. train and tune four models on train + validation
src/evaluate.py        3. test-set metrics, confusion matrices, charts
src/robustness.py      4. tests on hidden websites and without cleaning
src/demo_examples.py   5. random test articles for the app's example list
src/models.py          TF-IDF features and the saved model object
src/predictor.py       prediction and word-by-word explanation
models/                saved models (final_model.joblib is used by the app)
reports/               metrics, tuning log, figures
tests/                 automated tests
```

## How it works

1. **Clean:** one standard form for each Bangla letter; remove links, digits, English, website names and month names.
2. **Split:** near-identical articles always go into the same split, so the test set is never a copy of training data.
3. **Features:** TF-IDF of words, word pairs and pieces of 3-5 letters, learned from training data only.
4. **Tune:** 41 settings compared by macro F1 on validation data, including class weights and oversampling.
5. **Calibrate:** Platt scaling turns the model's score into a probability.
6. **Explain:** remove each word in turn and measure how much the score changes.

## Upload to GitHub

Create an empty repository on github.com, then run in this folder:

```bash
git init
git add .
git commit -m "Bangla fake news detection project"
git branch -M main
git remote add origin https://github.com/YOUR-NAME/YOUR-REPOSITORY.git
git push -u origin main
```

`.gitignore` keeps the dataset out, because GitHub rejects files above 100 MB.

## Dataset

Hossain, M. Z., Rahman, M. A., Islam, M. S., & Kar, S. (2020). *BanFakeNews: A Dataset for Detecting Fake News
in Bangla.* LREC 2020. https://aclanthology.org/2020.lrec-1.349/
