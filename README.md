# Spam Email Detector (TensorFlow)

A deep learning project that classifies emails as **Spam** or **Ham (Not Spam)** using TensorFlow / Keras, based on the Geeksforgeeks article [Detecting Spam Emails Using Tensorflow in Python](https://www.geeksforgeeks.org/nlp/detecting-spam-emails-using-tensorflow-in-python).

**Live web app:** https://spam-email-detector-ai.vercel.app — paste an email and classify it in the browser using the exact trained LSTM model exported to TensorFlow.js (no Python backend needed).

## What it does

1. **Loads** `Emails.csv` (5,171 labeled emails, columns: `label`, `text`, `label_num`).
2. **Balances** the imbalanced dataset by downsampling Ham to match Spam (1,499 each).
3. **Cleans** text: removes `Subject`, punctuation, and English stopwords.
4. **Visualizes** class distribution and word clouds for Ham and Spam.
5. **Tokenizes & pads** sequences to length 100 (80/20 train/test split).
6. **Builds** an `Embedding -> LSTM(16) -> Dense(32, relu) -> Dense(1, sigmoid)` model.
7. **Trains** with `EarlyStopping` and `ReduceLROnPlateau`, then evaluates accuracy.
8. **Saves** the trained model (`spam_model.keras`) and tokenizer (`tokenizer.pkl`) for predicting new emails.

> Note: the tutorial used `BinaryCrossentropy(from_logits=True)` with a `sigmoid` output; this project uses `from_logits=False` (the correct setting for probability outputs) and `Input(shape=(max_len,))` instead of the deprecated `input_length` argument.

## Installation

Requires Python 3.9+ (TensorFlow supports up to Python 3.12/3.13 depending on version).

```bash
git clone https://github.com/farhanmugdho/Spam-Email-Detector.git
cd Spam-Email-Detector

python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Run

### Train and evaluate

```bash
python spam_email_detector.py
```

This prints the label distribution, model summary, training progress, and test loss/accuracy, and saves:
- `spam_model.keras` — trained TensorFlow model
- `tokenizer.pkl` — fitted Keras tokenizer
- `outputs/*.png` — class distribution, word clouds, accuracy plot

To also display plots in a window:

```bash
python spam_email_detector.py --show-plots
```

### Predict a new email

```bash
python spam_email_detector.py --predict "Subject: Congratulations! You won a free prize. Claim your reward now."
```

Output example:

```text
Prediction: SPAM (spam probability: 0.9632)
```

### Use in Python

```python
from spam_email_detector import predict_email

label, probability = predict_email("Meeting moved to 3 PM tomorrow. Please confirm.")
print(label, probability)
```

## Web app (Vercel)

The `web/` folder holds a static browser app powered by TensorFlow.js. It loads the exact weights exported from `spam_model.keras` (`export_web_model.py`), applies the same cleaning + tokenization as Python, and predicts Spam/Ham client-side.

Run locally:
```bash
python spam_email_detector.py   # train (creates spam_model.keras + tokenizer.pkl)
python export_web_model.py      # export weights into web/model/ + web/tokenizer.json
cd web
npx serve .
```

Deploy on Vercel: the root `vercel.json` sets `"rootDirectory": "web"`, so importing this GitHub repo into Vercel deploys the web app directly.

## Project structure

```text
.
├── spam_email_detector.py  # Full training + prediction pipeline (script)
├── spam_email_detector.ipynb  # Step-by-step notebook version of the article
├── export_web_model.py     # Exports trained Keras weights for TensorFlow.js
├── Emails.csv              # Dataset (5,171 labeled emails, from GeeksforGeeks)
├── requirements.txt        # Python dependencies
├── vercel.json             # Vercel config (rootDirectory: web)
├── web/                    # Vercel web app (TensorFlow.js)
│   ├── index.html
│   ├── app.js
│   ├── styles.css
│   ├── tokenizer.json
│   └── model/              # Exported float32 weights + meta.json
├── README.md
├── .gitignore
├── spam_model.keras        # Generated after training (ignored by git)
├── tokenizer.pkl           # Generated after training (ignored by git)
└── outputs/                # Generated plots (ignored by git)
```

## Dataset

`Emails.csv` is the dataset linked in the article ([spam_ham_dataset.csv](https://media.geeksforgeeks.org/wp-content/uploads/20250320162008521713/spam_ham_dataset.csv)), derived from the Enron-Spam dataset: 3,672 Ham and 1,499 Spam emails.

## Based on

GeeksforGeeks — [Detecting Spam Emails Using Tensorflow in Python](https://www.geeksforgeeks.org/nlp/detecting-spam-emails-using-tensorflow-in-python).
