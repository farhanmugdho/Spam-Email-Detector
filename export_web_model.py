"""
Export the trained TensorFlow model + tokenizer for the Vercel web app.

Run after `python spam_email_detector.py`:
    python export_web_model.py

Writes:
    web/model/*.bin       - Raw float32 weights of Embedding, LSTM, and Dense layers
    web/tokenizer.json    - Keras word_index, settings, and English stopwords

The browser loads these weights into an identical TensorFlow.js model, so the
web app runs the exact same LSTM classifier with no Python server required.
"""

import json
import os
import pickle

import nltk
import numpy as np
import tensorflow as tf
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)

MODEL_PATH = "spam_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"
WEB_MODEL_DIR = os.path.join("web", "model")
WEB_TOKENIZER_PATH = os.path.join("web", "tokenizer.json")
MAX_LEN = 100

os.makedirs(WEB_MODEL_DIR, exist_ok=True)

model = tf.keras.models.load_model(MODEL_PATH)
with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

layers = model.layers
embedding, lstm, dense1, dense2 = layers[0], layers[1], layers[2], layers[3]
emb_w, lstm_k, lstm_r, lstm_b, d1_k, d1_b, d2_k, d2_b = model.get_weights()

weights = {
    "embedding": emb_w,
    "lstm_kernel": lstm_k,
    "lstm_recurrent": lstm_r,
    "lstm_bias": lstm_b,
    "dense1_kernel": d1_k,
    "dense1_bias": d1_b,
    "dense2_kernel": d2_k,
    "dense2_bias": d2_b,
}
for name, arr in weights.items():
    arr.astype(np.float32).tofile(os.path.join(WEB_MODEL_DIR, f"{name}.bin"))

meta = {
    "vocab_size": int(embedding.input_dim),
    "output_dim": int(embedding.output_dim),
    "max_len": MAX_LEN,
    "lstm_units": int(lstm.units),
    "dense1_units": int(dense1.units),
    "shapes": {name: list(arr.shape) for name, arr in weights.items()},
}
with open(os.path.join(WEB_MODEL_DIR, "meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f)

payload = {
    "word_index": tokenizer.word_index,
    "max_len": MAX_LEN,
    "num_words": tokenizer.num_words,
    "filters": tokenizer.filters,
    "lower": tokenizer.lower,
    "split": tokenizer.split,
    "stopwords": sorted(stopwords.words("english")),
    "vocab_size": len(tokenizer.word_index) + 1,
}
with open(WEB_TOKENIZER_PATH, "w", encoding="utf-8") as f:
    json.dump(payload, f, separators=(",", ":"))

print(f"Exported model weights to {WEB_MODEL_DIR}")
print(f"Exported tokenizer ({len(tokenizer.word_index)} words) to {WEB_TOKENIZER_PATH}")
