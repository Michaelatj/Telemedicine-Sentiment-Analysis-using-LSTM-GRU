# Indonesian Telemedicine Sentiment Analysis

Three-class sentiment classification (`Negative`, `Neutral`, `Positive`) of Indonesian reviews for Alodokter, Halodoc, and KlikDokter. The main comparison is **LSTM vs GRU**, with **TF-IDF + Logistic Regression** as a classical baseline and a fine-tuned **IndoBERT** as a pretrained reference.

**Live demo:** https://huggingface.co/spaces/MichaelAndreasTjendra/telemedicine-sentiment

## Results

| Model | Test Macro F1 |
|---|---:|
| IndoBERT | **0.790** |
| TF-IDF + Logistic Regression | 0.720 |
| GRU | 0.707 |
| LSTM | 0.706 |

LSTM and GRU perform about the same. The `Neutral` class is the hardest one: it makes up only 3.6% of the data (IndoBERT reaches an F1 of 0.500 on it).

## Dataset

[A Weighted Sentiment Dataset for Indonesian Telemedicine Text Classification](https://data.mendeley.com/datasets/rmmmf2dp8d/3): 19,680 Play Store reviews, licensed under CC BY 4.0.

Download the CSV from the [author repository](https://github.com/IhyaKhoir/A-Weighted-Sentiment-Dataset-for-Indonesian-Telemedicine-Text-Classification) and place it at:

```text
data/raw/WeightedSentimentTelemedicineDataset.csv
```

Only the review text is used as model input. The `rating`, `app_name`, `platform`, and `weight` columns are not used as features.

## Method

- **Cleaning:** lowercase, remove HTML and URLs, normalize whitespace. No stopword removal or stemming, so negation words are preserved.
- **Split:** about 70/15/15 with `StratifiedGroupKFold` (13,737 / 2,945 / 2,946 rows). Identical texts stay in the same split.
- **LSTM and GRU:** shared tokenizer (8,000 words, 38 tokens), 100-d embedding, 64 recurrent units, dropout 0.30.
- **IndoBERT:** `indobenchmark/indobert-base-p1`, 64 tokens, learning rate 2e-5, best epoch chosen by validation Macro F1.

## Repository structure

```text
├── data/          raw and processed data (not committed)
├── notebooks/     experiments, run in numeric order
├── src/           shared preprocessing and model code
├── space/         Gradio app deployed to Hugging Face Spaces
├── artifacts/     trained models, metrics, figures (not committed)
├── docs/          experiment protocol and task allocation
├── reports/       proposal and report outline
└── scripts/       helper scripts
```

## Setup

Python 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, use `python3.11 -m venv .venv` and `source .venv/bin/activate`.

## Reproducing the experiments

| Notebook | Purpose |
|---|---|
| `01_data_exploration` | data quality and class distribution |
| `02_preprocessing` | cleaning, splitting, tokenizer |
| `03_tfidf_baseline` | TF-IDF + Logistic Regression |
| `04_lstm_model` | LSTM training |
| `05_gru_model` | GRU training |
| `06_model_evaluation` | test set evaluation |
| `07_indobert` | IndoBERT fine-tuning (needs a GPU, e.g. Kaggle) |

Notebook 07 reads `train.csv`, `validation.csv`, and `test.csv` from notebook 02. Set `DATA_DIR` to where you uploaded them.

## Demo

The app in `space/` shows the predictions of all four models side by side. It runs on Hugging Face Spaces, where it also needs these files next to `app.py`:

- `tfidf_logreg.joblib`, `lstm_best.keras`, `gru_best.keras` from `artifacts/models/`
- `keras_tokenizer.json`, a renamed copy of `data/processed/tokenizer.json`

IndoBERT is loaded from [MichaelAndreasTjendra/indobert-sentiment](https://huggingface.co/MichaelAndreasTjendra/indobert-sentiment).

This is a course project and must not be used for medical decisions.

## Citation

Athallah, F. W., Ulumudin, I. C., Sutoyo, R., & Andangsari, E. W. (2026). *A weighted sentiment dataset for Indonesian telemedicine text classification*. Data in Brief, 68, 113172. https://doi.org/10.1016/j.dib.2026.113172
