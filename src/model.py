from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Dropout, LSTM, Dense


def build_lstm_model(vocab_size=10000, max_len=50, lstm_units=200):
    model = Sequential([
        Embedding(vocab_size, 100, input_length=max_len),
        Dropout(0.2),
        LSTM(lstm_units),
        Dropout(0.2),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["acc"])
    return model
