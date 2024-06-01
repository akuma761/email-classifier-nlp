import re
import nltk
import pandas as pd
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from tensorflow.keras.preprocessing.sequence import pad_sequences

nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

STOPWORDS = stopwords.words("english")


def clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"(http|https|www)(:|\.)\S+\.com", " ", text)
    text = re.sub(r"[^\w\d]", " ", text)
    text = " ".join(t for t in text.split() if t not in STOPWORDS)
    return text


def load_data(train_path: str, test_path: str = None):
    train = pd.read_csv(train_path, encoding="latin-1")
    test = pd.read_csv(test_path or train_path, encoding="latin-1")
    train["Label"] = train["Label"].map({"Non-Spam": 0, "Spam": 1})
    test["Label"] = test["Label"].map({"Non-Spam": 0, "Spam": 1})
    return train, test


def build_tokenizer(texts, vocab_size=10000):
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<unk>"],
        min_frequency=2,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def prepare_sequences(tokenizer, texts, max_len=50):
    encoded = tokenizer.encode_batch(texts)
    seqs = [enc.ids for enc in encoded]
    return pad_sequences(seqs, padding="pre", truncating="pre", maxlen=max_len)
