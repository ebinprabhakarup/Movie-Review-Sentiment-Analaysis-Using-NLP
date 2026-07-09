from preprocess import clean_text
from vectorizer import vectorize

def predict(text, model, vocab):

    text = clean_text(text)

    vector = vectorize(text, vocab)

    prediction = model.predict([vector])[0]

    if prediction == 1:
        return "Positive"
    else:
        return "Negative"