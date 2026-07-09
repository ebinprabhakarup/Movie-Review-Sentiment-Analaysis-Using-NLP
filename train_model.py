import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from preprocess import clean_text
from vectorizer import build_vocab, vectorize


def load_reviews(path, label):

    texts = []
    labels = []

    for file in os.listdir(path):

        with open(os.path.join(path, file), encoding="utf8") as f:
            texts.append(f.read())
            labels.append(label)

    return texts, labels


# dataset paths
pos_path = "dataset/aclImdb/train/pos"
neg_path = "dataset/aclImdb/train/neg"


# load reviews
pos_texts, pos_labels = load_reviews(pos_path, 1)
neg_texts, neg_labels = load_reviews(neg_path, 0)


# combine dataset
texts = pos_texts + neg_texts
labels = pos_labels + neg_labels


# clean text
texts = [clean_text(t) for t in texts]


# build vocabulary
vocab = build_vocab(texts)


# build vocabulary
vocab = build_vocab(texts)


# convert text → vectors
X = np.array([vectorize(t, vocab) for t in texts])


# train model
model = LogisticRegression(max_iter=1000)
model.fit(X, labels)

print("✅ Model training completed!")