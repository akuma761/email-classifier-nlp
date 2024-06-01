import os
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tokenizers import Tokenizer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from src.model import build_lstm_model
from src.preprocess import clean


def train_model(x_train, y_train, x_test, y_test, epochs=5, batch_size=32):
    model = build_lstm_model()
    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_test, y_test),
        verbose=1,
    )
    return model, history


def save_model_artifacts(model, tokenizer, output_dir, max_len=50, vocab_size=10000):
    os.makedirs(output_dir, exist_ok=True)
    model.save(os.path.join(output_dir, "model.h5"))
    tokenizer.save(os.path.join(output_dir, "tokenizer.json"))
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump({"max_len": max_len, "vocab_size": vocab_size}, f)


def predict_from_artifacts(output_dir, text):
    model = load_model(os.path.join(output_dir, "model.h5"))
    tokenizer = Tokenizer.from_file(os.path.join(output_dir, "tokenizer.json"))
    with open(os.path.join(output_dir, "config.json")) as f:
        config = json.load(f)
    cleaned = clean(text)
    encoded = tokenizer.encode(cleaned)
    padded = pad_sequences([encoded.ids], padding="pre", truncating="pre", maxlen=config["max_len"])
    prob = float(model.predict(padded, verbose=0)[0][0])
    label = "Spam" if prob >= 0.5 else "Non-Spam"
    return {"text": text, "label": label, "spam_probability": round(prob, 4)}


def plot_history(history, save_path=None):
    hist_df = pd.DataFrame(history.history)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    hist_df[["acc", "val_acc"]].plot(ax=ax1, title="Accuracy")
    hist_df[["loss", "val_loss"]].plot(ax=ax2, title="Loss")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=100)
        plt.close(fig)
    else:
        plt.show()


def evaluate_model(model, x_test, y_test, output_dir=None):
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {acc:.4f}")

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "metrics.json"), "w") as f:
            json.dump({"loss": round(loss, 4), "accuracy": round(acc, 4)}, f)

    return acc
