"""Data dan fold bersama untuk cross validation serta pembanding stemming."""
from functools import lru_cache

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.model_selection import StratifiedGroupKFold
from tensorflow.keras.preprocessing.text import text_to_word_sequence

from src.config import PROCESSED_DIR, RANDOM_SEED

stemmer = StemmerFactory().create_stemmer()


@lru_cache(maxsize=None)
def stem_word(word):
    return stemmer.stem(word) or word


def stem_text(text):
    return " ".join(stem_word(w) for w in text_to_word_sequence(text)) or text


def load_cv_data():
    # train + validation saja, test tidak disentuh
    df = pd.concat(
        [pd.read_csv(PROCESSED_DIR / f"{n}.csv") for n in ("train", "validation")],
        ignore_index=True,
    )
    plain = df["review_clean"].astype(str)
    stemmed = plain.map(stem_text)
    y = df["label_id"].to_numpy()
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_SEED)
    folds = list(splitter.split(df, y, stemmed))
    return {"tanpa stemming": plain, "stemming": stemmed}, y, folds
