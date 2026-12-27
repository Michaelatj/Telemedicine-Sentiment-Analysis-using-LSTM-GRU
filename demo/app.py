"""Demo web analisis sentimen ulasan aplikasi telemedicine.

Jalankan dari folder project: streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st
import tensorflow as tf

from src.config import CLASS_NAMES, MODEL_DIR, PROCESSED_DIR
from src.preprocessing import clean_text
from src.sequence_data import load_tokenizer, texts_to_padded_sequences

MAX_LENGTH = 38
LABELS = {"Negative": "Negatif", "Neutral": "Netral", "Positive": "Positif"}
COLORS = {"Negative": "#B5423A", "Neutral": "#8A6D1D", "Positive": "#1F7A4D"}
# Macro F1 pada data uji, dari notebook 06
SCORES = {"TF-IDF + Logistic Regression": 0.720, "LSTM": 0.706, "GRU": 0.707}
EXAMPLES = {
    "Pujian": "Dokternya ramah dan responnya cepat, sangat membantu sekali",
    "Keluhan": "Sudah bayar tapi dokternya tidak membalas sama sekali",
    "Negasi": "Ga bikin nyesel pakai aplikasi ini",
    "Campuran": "Aplikasinya membantu, tapi obatnya lama sekali sampai",
}

st.set_page_config(page_title="Cek Sentimen Ulasan Telemedicine", page_icon="🩺")


@st.cache_resource(show_spinner="Memuat model...")
def load_models():
    return (
        joblib.load(MODEL_DIR / "tfidf_logreg.joblib"),
        tf.keras.models.load_model(MODEL_DIR / "lstm_best.keras"),
        tf.keras.models.load_model(MODEL_DIR / "gru_best.keras"),
        load_tokenizer(PROCESSED_DIR / "tokenizer.json"),
    )


def predict(text):
    baseline, lstm, gru, tokenizer = load_models()
    padded = texts_to_padded_sequences([text], tokenizer, MAX_LENGTH)
    return {
        "TF-IDF + Logistic Regression": baseline.predict_proba([text])[0],
        "LSTM": lstm.predict(padded, verbose=0)[0],
        "GRU": gru.predict(padded, verbose=0)[0],
    }


def use_example(sentence):
    st.session_state.review = sentence


def show_result(name, probs):
    best = CLASS_NAMES[int(probs.argmax())]
    with st.container(border=True):
        st.markdown(f"**{name}**  \nMacro F1 data uji: {SCORES[name]:.3f}")
        st.markdown(
            f"<div style='font-size:2rem;font-weight:700;color:{COLORS[best]}'>"
            f"{LABELS[best]}</div>",
            unsafe_allow_html=True,
        )
        for label, p in zip(CLASS_NAMES, probs):
            st.progress(float(p), text=f"{LABELS[label]} {p:.0%}")


st.title("Cek sentimen ulasan telemedicine")
st.write(
    "Tulis ulasan tentang aplikasi seperti Halodoc, Alodokter, atau KlikDokter. "
    "Tiga model akan menebak apakah isinya negatif, netral, atau positif."
)

with st.expander("Cara memakai"):
    st.markdown(
        "1. Ketik ulasan berbahasa Indonesia, atau pilih salah satu contoh.\n"
        "2. Tekan **Analisis ulasan**.\n"
        "3. Bandingkan hasil ketiga model. Persentase menunjukkan keyakinan model, "
        "bukan peluang jawabannya benar."
    )

columns = st.columns(len(EXAMPLES))
for column, (title, sentence) in zip(columns, EXAMPLES.items()):
    column.button(title, on_click=use_example, args=(sentence,), use_container_width=True)

review = st.text_area("Ulasan", key="review", height=120, placeholder="Contoh: dokternya lama sekali membalas")

if st.button("Analisis ulasan", type="primary"):
    text = clean_text(review)
    if not text:
        st.warning("Ulasan masih kosong. Tulis beberapa kata dulu.")
    else:
        results = predict(text)
        for name, probs in results.items():
            show_result(name, probs)

        if len({int(p.argmax()) for p in results.values()}) > 1:
            st.info("Model tidak sepakat. Ulasan seperti ini layak dicek manual.")
        if len(text.split()) > MAX_LENGTH:
            st.caption(f"LSTM dan GRU hanya membaca sekitar {MAX_LENGTH} token pertama.")

st.divider()
st.caption(
    "Demo tugas kuliah. Kelas netral paling sering salah karena datanya sedikit. "
    "Jangan dipakai untuk keputusan medis."
)
