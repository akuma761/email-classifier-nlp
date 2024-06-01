# Email/SMS Spam Classifier

A binary spam classifier using an LSTM neural network built with TensorFlow/Keras.

## Overview

This project classifies SMS messages as **Spam** or **Non-Spam** using a deep learning pipeline:

1. **Text cleaning** — lowercasing, URL removal, punctuation stripping, stopword removal
2. **Tokenization** — Keras `Tokenizer` with vocab_size=5000, padded sequences (max_len=30)
3. **Model** — Embedding (5000,100) → Dropout(0.2) → LSTM(200) → Dropout(0.2) → Dense(1, sigmoid)

## Project Structure

```
email-classifier/
├── data/               # Dataset (CSV files)
├── notebooks/          # Jupyter notebooks
├── src/                # Python modules
│   ├── preprocess.py   # Text cleaning & tokenization
│   ├── model.py        # LSTM model definition
│   └── train.py        # Training & evaluation
├── run.py              # Entry point script
├── requirements.txt
└── README.md
```

## Usage

```bash
pip install -r requirements.txt
python run.py
```

## Dataset

The model uses the Kaggle [Email Classification NLP](https://www.kaggle.com/) dataset with ~957 labeled SMS messages.
