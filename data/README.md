# Getting the dataset

The raw files are not stored in this repository because GitHub rejects files above 100 MB.
**You do not need them to run the app**, only to retrain the models.

1. Open https://www.kaggle.com/datasets/cryptexcode/banfakenews and press *Download* (free Kaggle account).
2. Unzip, and copy these files into `data/raw/`:

| File | Rows | Used for |
|---|---|---|
| `Authentic-48K.csv` | 48,678 | authentic news |
| `Fake-1K.csv` | 1,299 | fake news |
| `LabeledFake-1K.csv` | 1,299 | the same fake articles with their type (satire, clickbait, misleading); used for analysis only |

`LabeledAuthentic-7K.csv` is not needed.

Please cite: Hossain, M. Z., Rahman, M. A., Islam, M. S., & Kar, S. (2020). *BanFakeNews: A Dataset for
Detecting Fake News in Bangla.* LREC 2020, pp. 2862-2871. https://aclanthology.org/2020.lrec-1.349/
