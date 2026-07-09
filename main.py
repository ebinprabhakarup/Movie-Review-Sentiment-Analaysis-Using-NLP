from train_model import model, vocab
from preprocess import clean_text
from vectorizer import vectorize
import numpy as np


while True:

    text = input("Enter a review: ")

    cleaned = clean_text(text)

    vector = np.array(vectorize(cleaned, vocab)).reshape(1, -1)

    prediction = model.predict(vector)[0]

    if prediction == 1:
        print("😊 Positive Review")
    else:
        print("😠 Negative Review")