import os
import json
import logging
import threading
from flask import Flask, request, jsonify, send_file
from src.preprocess import load_data, clean, build_tokenizer, prepare_sequences
from src.train import train_model, plot_history, evaluate_model, save_model_artifacts, predict_from_artifacts

app = Flask(__name__)
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
LOCK = threading.Lock()


def setup_logging():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    log_path = os.path.join(OUTPUT_DIR, "run.log")
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logging.getLogger().addHandler(logging.StreamHandler())
    return log_path


setup_logging()


def _train(epochs, batch_size):
    train_path = os.path.join(os.path.dirname(__file__), "data", "SMS_train.csv")
    logging.info("Loading data...")
    train, test = load_data(train_path)

    logging.info("Cleaning text...")
    train["cleaned"] = train["Message_body"].apply(clean)
    test_cleaned = test["Message_body"].apply(clean)

    logging.info("Building tokenizer...")
    tokenizer = build_tokenizer(train["cleaned"])

    logging.info("Preparing sequences...")
    x_train = prepare_sequences(tokenizer, train["cleaned"])
    x_test = prepare_sequences(tokenizer, test_cleaned)
    y_train, y_test = train["Label"].values, test["Label"].values

    logging.info(f"Train shape: {x_train.shape}, Test shape: {x_test.shape}")
    logging.info(f"Spam ratio — Train: {y_train.mean():.3f}, Test: {y_test.mean():.3f}")

    logging.info("Training model...")
    model, history = train_model(x_train, y_train, x_test, y_test,
                                 epochs=epochs, batch_size=batch_size)

    save_model_artifacts(model, tokenizer, OUTPUT_DIR)

    plot_path = os.path.join(OUTPUT_DIR, "acc_loss.png")
    plot_history(history, save_path=plot_path)
    evaluate_model(model, x_test, y_test, output_dir=OUTPUT_DIR)

    logging.info("Training complete")


@app.route("/api/train", methods=["POST"])
def train():
    if LOCK.locked():
        return jsonify({"error": "Training already in progress"}), 400
    data = request.get_json(silent=True) or {}
    epochs = data.get("epochs", 5)
    batch_size = data.get("batch-size", 32)

    def task():
        try:
            _train(epochs, batch_size)
        except Exception as e:
            logging.exception("Training failed")

    thread = threading.Thread(target=task)
    thread.start()
    return jsonify({"message": "Training started"})


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text")
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    model_path = os.path.join(OUTPUT_DIR, "model.h5")
    if not os.path.exists(model_path):
        return jsonify({"error": "No trained model found. Hit /api/train first."}), 400
    result = predict_from_artifacts(OUTPUT_DIR, text)
    return jsonify(result)


@app.route("/api/metrics", methods=["GET"])
def metrics():
    metrics_path = os.path.join(OUTPUT_DIR, "metrics.json")
    if not os.path.exists(metrics_path):
        return jsonify({"error": "No metrics found. Train first."}), 404
    return jsonify(json.load(open(metrics_path)))


@app.route("/api/plots/<name>", methods=["GET"])
def plots(name):
    file_path = os.path.join(OUTPUT_DIR, name)
    if not os.path.exists(file_path):
        return jsonify({"error": "Plot not found. Train first."}), 404
    return send_file(file_path)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
