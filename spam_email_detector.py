"""
Detecting Spam Emails Using TensorFlow
======================================

End-to-end spam/ham email classifier based on the GeeksforGeeks tutorial:
https://www.geeksforgeeks.org/nlp/detecting-spam-emails-using-tensorflow-in-python

Steps:
  1. Import required libraries
  2. Load the dataset (Emails.csv)
  3. Balance the dataset (downsample Ham to match Spam)
  4. Clean the text (remove "Subject", punctuation, stopwords)
  5. Visualize word clouds for Ham and Spam
  6. Tokenization and padding
  7. Define the Embedding + LSTM model
  8. Train with EarlyStopping and ReduceLROnPlateau, evaluate, and plot accuracy
  9. Save model + tokenizer and predict new emails

Usage:
  python spam_email_detector.py                     # train, evaluate, save
  python spam_email_detector.py --predict "text"    # classify one email
  python spam_email_detector.py --show-plots         # also display plots
"""

import argparse
import os
import pickle
import string
import warnings

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from wordcloud import WordCloud

warnings.filterwarnings("ignore")

# ---------- Configuration ----------
DATA_PATH = "Emails.csv"
MODEL_PATH = "spam_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"
OUTPUT_DIR = "outputs"
MAX_LEN = 100
TEST_SIZE = 0.2
RANDOM_STATE = 42
EPOCHS = 20
BATCH_SIZE = 32

nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))
PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


# ---------- Step 4: Text cleaning ----------
def remove_punctuations(text):
    """Remove punctuation characters from text."""
    return str(text).translate(PUNCTUATION_TABLE)


def remove_stopwords(text):
    """Lowercase text and remove English stopwords."""
    imp_words = []
    for word in str(text).split():
        word = word.lower()
        if word not in STOP_WORDS:
            imp_words.append(word)
    return " ".join(imp_words)


def clean_text(text):
    """Apply the full cleaning pipeline used in the article."""
    text = str(text).replace("Subject", "")
    text = remove_punctuations(text)
    return remove_stopwords(text)


# ---------- Step 2 & 3: Load and balance ----------
def load_and_balance(data_path=DATA_PATH):
    data = pd.read_csv(data_path)
    print(f"Loaded dataset: {data.shape[0]} rows, {data.shape[1]} columns")
    print("Label distribution before balancing:")
    print(data["label"].value_counts().to_string())

    ham_msg = data[data["label"] == "ham"]
    spam_msg = data[data["label"] == "spam"]

    # Downsample Ham emails to match the number of Spam emails
    ham_msg_balanced = ham_msg.sample(n=len(spam_msg), random_state=RANDOM_STATE)
    balanced_data = pd.concat([ham_msg_balanced, spam_msg]).reset_index(drop=True)

    print("\nLabel distribution after balancing:")
    print(balanced_data["label"].value_counts().to_string())
    return data, balanced_data


# ---------- Step 5: Visualizations ----------
def plot_label_distribution(data, title, filename, show=False):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.figure(figsize=(6, 4))
    sns.countplot(x="label", data=data)
    plt.title(title)
    plt.xticks(ticks=[0, 1], labels=["Ham (Not Spam)", "Spam"])
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=120)
    print(f"Saved plot: {path}")
    if show:
        plt.show()
    plt.close()


def plot_word_cloud(data, typ, show=False):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    email_corpus = " ".join(data["text"])
    wc = WordCloud(background_color="black", max_words=100, width=800, height=400).generate(
        email_corpus
    )
    plt.figure(figsize=(8, 5))
    plt.imshow(wc, interpolation="bilinear")
    plt.title(f"WordCloud for {typ} Emails", fontsize=15)
    plt.axis("off")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"wordcloud_{typ.lower()}.png")
    plt.savefig(path, dpi=120)
    print(f"Saved plot: {path}")
    if show:
        plt.show()
    plt.close()


def plot_accuracy(history, show=False):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Model Accuracy")
    plt.ylabel("Accuracy")
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "model_accuracy.png")
    plt.savefig(path, dpi=120)
    print(f"Saved plot: {path}")
    if show:
        plt.show()
    plt.close()


# ---------- Step 6: Tokenization and padding ----------
def prepare_sequences(texts, labels):
    train_X, test_X, train_Y, test_Y = train_test_split(
        texts, labels, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(train_X)

    train_sequences = pad_sequences(
        tokenizer.texts_to_sequences(train_X),
        maxlen=MAX_LEN,
        padding="post",
        truncating="post",
    )
    test_sequences = pad_sequences(
        tokenizer.texts_to_sequences(test_X),
        maxlen=MAX_LEN,
        padding="post",
        truncating="post",
    )

    train_Y = (train_Y == "spam").astype(int)
    test_Y = (test_Y == "spam").astype(int)
    return tokenizer, train_sequences, test_sequences, train_Y, test_Y


# ---------- Step 7: Define the model ----------
def build_model(vocab_size):
    model = tf.keras.models.Sequential(
        [
            tf.keras.layers.Input(shape=(MAX_LEN,)),
            tf.keras.layers.Embedding(
                input_dim=vocab_size, output_dim=32
            ),
            tf.keras.layers.LSTM(16),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),  # Output layer
        ]
    )

    # The output layer uses sigmoid, so predictions are probabilities (not logits).
    model.compile(
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


# ---------- Step 8: Train ----------
def train(show_plots=False):
    data, balanced_data = load_and_balance()
    plot_label_distribution(data, "Original Distribution of Spam and Ham Emails",
                            "label_distribution_original.png", show=show_plots)
    plot_label_distribution(balanced_data, "Balanced Distribution of Spam and Ham Emails",
                            "label_distribution_balanced.png", show=show_plots)

    # Step 4: Clean the text
    balanced_data["text"] = balanced_data["text"].apply(clean_text)
    print("\nSample cleaned emails:")
    print(balanced_data[["label", "text"]].head(3).to_string())

    # Step 5: Word clouds
    plot_word_cloud(balanced_data[balanced_data["label"] == "ham"], "Non-Spam", show=show_plots)
    plot_word_cloud(balanced_data[balanced_data["label"] == "spam"], "Spam", show=show_plots)

    # Step 6: Tokenization and padding
    tokenizer, train_sequences, test_sequences, train_Y, test_Y = prepare_sequences(
        balanced_data["text"], balanced_data["label"]
    )
    vocab_size = len(tokenizer.word_index) + 1
    print(f"\nVocabulary size: {vocab_size}")

    # Step 7: Define the model
    model = build_model(vocab_size)
    model.summary()

    # Step 8: Train the model
    es = EarlyStopping(patience=3, monitor="val_accuracy", restore_best_weights=True)
    lr = ReduceLROnPlateau(patience=2, monitor="val_loss", factor=0.5, verbose=0)

    history = model.fit(
        train_sequences,
        train_Y,
        validation_data=(test_sequences, test_Y),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[lr, es],
    )

    test_loss, test_accuracy = model.evaluate(test_sequences, test_Y)
    print("\nTest Loss :", round(test_loss, 4))
    print("Test Accuracy :", round(test_accuracy, 4))

    plot_accuracy(history, show=show_plots)

    model.save(MODEL_PATH)
    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)
    print(f"\nSaved model to {MODEL_PATH} and tokenizer to {TOKENIZER_PATH}")
    return model, tokenizer


# ---------- Prediction ----------
def load_model_and_tokenizer():
    if not (os.path.isfile(MODEL_PATH) and os.path.isfile(TOKENIZER_PATH)):
        raise FileNotFoundError(
            "Trained model/tokenizer not found. Run `python spam_email_detector.py` first."
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


def predict_email(text, model=None, tokenizer=None):
    """Return ('spam'|'ham', probability_of_spam) for a single email text."""
    if model is None or tokenizer is None:
        model, tokenizer = load_model_and_tokenizer()
    cleaned = clean_text(text)
    sequence = pad_sequences(
        tokenizer.texts_to_sequences([cleaned]),
        maxlen=MAX_LEN,
        padding="post",
        truncating="post",
    )
    prob = float(model.predict(sequence, verbose=0)[0][0])
    return ("spam" if prob >= 0.5 else "ham", prob)


def main():
    parser = argparse.ArgumentParser(description="TensorFlow Spam Email Detector")
    parser.add_argument("--predict", type=str, help="Classify a single email text")
    parser.add_argument("--show-plots", action="store_true", help="Display plots in a window")
    args = parser.parse_args()

    if args.predict:
        label, prob = predict_email(args.predict)
        print(f"Prediction: {label.upper()} (spam probability: {prob:.4f})")
    else:
        train(show_plots=args.show_plots)
        sample = (
            "Subject: WIN A FREE PRIZE!!! Click now to claim your cash bonus "
            "and limited time offer."
        )
        label, prob = predict_email(sample)
        print(f"Sample prediction: {label.upper()} (spam probability: {prob:.4f})")


if __name__ == "__main__":
    main()
