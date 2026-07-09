def build_vocab(texts):

    word_counts = {}

    for text in texts:
        for word in text.split():

            if word not in word_counts:
                word_counts[word] = 1
            else:
                word_counts[word] += 1

    # sort words by frequency
    sorted_words = sorted(word_counts, key=word_counts.get, reverse=True)

    # create vocabulary dictionary
    vocab = {}

    for i, word in enumerate(sorted_words):
        vocab[word] = i

    return vocab


def vectorize(text, vocab):

    vector = [0] * len(vocab)

    for word in text.split():

        if word in vocab:
            index = vocab[word]
            vector[index] += 1

    return vector