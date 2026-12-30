import spaces
import gradio as gr
import joblib
import tensorflow as tf
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocessing import clean_text
from sequence_data import load_tokenizer, texts_to_padded_sequences

# ganti USERNAME dengan username Hugging Face kamu
REPO = "USERNAME/indobert-sentiment"
NAMES = ["Negative", "Neutral", "Positive"]
MAX_LENGTH_RNN = 38
MAX_LENGTH_BERT = 64

# TensorFlow dipaksa jalan di CPU, GPU pinjaman hanya untuk IndoBERT
tf.config.set_visible_devices([], "GPU")

baseline = joblib.load("tfidf_logreg.joblib")
lstm = tf.keras.models.load_model("lstm_best.keras")
gru = tf.keras.models.load_model("gru_best.keras")
keras_tokenizer = load_tokenizer("keras_tokenizer.json")

bert_tokenizer = AutoTokenizer.from_pretrained(REPO)
bert = AutoModelForSequenceClassification.from_pretrained(REPO).to("cuda").eval()


@spaces.GPU
def predict_bert(text):
    enc = bert_tokenizer(
        text, truncation=True, max_length=MAX_LENGTH_BERT, return_tensors="pt"
    ).to("cuda")
    with torch.no_grad():
        return bert(**enc).logits.softmax(dim=1)[0].cpu().tolist()


def as_label(probs):
    return {name: float(p) for name, p in zip(NAMES, probs)}


def predict(review):
    text = clean_text(review)
    if not text:
        raise gr.Error("Ulasan masih kosong. Tulis beberapa kata dulu.")

    # LSTM dan GRU memakai urutan token yang sama
    padded = texts_to_padded_sequences([text], keras_tokenizer, MAX_LENGTH_RNN)
    return (
        as_label(baseline.predict_proba([text])[0]),
        as_label(lstm.predict(padded, verbose=0)[0]),
        as_label(gru.predict(padded, verbose=0)[0]),
        as_label(predict_bert(text)),
    )


with gr.Blocks(title="Sentimen Ulasan Telemedicine") as demo:
    gr.Markdown(
        "# Sentimen ulasan telemedicine\n"
        "Perbandingan empat model. Demo tugas kuliah, bukan untuk keputusan medis."
    )
    review = gr.Textbox(label="Ulasan", lines=4)
    button = gr.Button("Analisis ulasan", variant="primary")

    # angka di judul adalah macro F1 pada data uji
    with gr.Row():
        outputs = [
            gr.Label(label="TF-IDF + LogReg (F1 0.720)"),
            gr.Label(label="LSTM (F1 0.706)"),
            gr.Label(label="GRU (F1 0.707)"),
            gr.Label(label="IndoBERT (F1 0.790)"),
        ]

    gr.Examples(
        examples=[
            "Dokternya ramah dan responnya cepat, sangat membantu sekali",
            "Sudah bayar tapi dokternya tidak membalas sama sekali",
            "Ga bikin nyesel pakai aplikasi ini",
            "Aplikasinya membantu, tapi obatnya lama sekali sampai",
        ],
        inputs=review,
    )
    button.click(predict, inputs=review, outputs=outputs)

if __name__ == "__main__":
    demo.launch()
