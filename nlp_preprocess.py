from pathlib import Path
import string
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer


# Initialisation NLTK 
def ensure_nltk():
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)


# Tache 1 — Chargement et normalisation de base
def load_text(path: str) -> str:
    text = Path(path).read_text(encoding="utf-8")
    return " ".join(text.split())
  

# Tache 2 — Segmentation en phrases
def split_sentences(text: str):
    return sent_tokenize(text)



# Tache 3 — Segmentation en mots
def tokenize_words(sentences):
    return [word_tokenize(s) for s in sentences]



# Tache 4 — Stop words
STOP_EN = set(stopwords.words("english"))

def drop_stopwords(tokenized):
    return [[w for w in sent if w.lower() not in STOP_EN] for sent in tokenized]


# Tache 5 — Ponctuation
PUNCT = set(string.punctuation)

def drop_punctuation(tokenized):
    return [[w for w in sent if w not in PUNCT] for sent in tokenized]


# Tache 6 — Minuscules avec exceptions
EXCEPT_UPPER = {"NLP", "DATA", "USA"}

def to_lower_with_exceptions(tokenized):
    out = []
    for sent in tokenized:
        row = []
        for w in sent:
            row.append(w if w in EXCEPT_UPPER else w.lower())
        out.append(row)
    return out


# Tache 7 — Reduction morphologique
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def stem(tokenized):
    return [[stemmer.stem(w) for w in sent] for sent in tokenized]

def lemmatize(tokenized):
    return [[lemmatizer.lemmatize(w) for w in sent] for sent in tokenized]


# Utilitaires
def flatten(tokenized):
    return [w for sent in tokenized for w in sent]

def export_tokens(tokens, out_path):
    Path(out_path).write_text("\n".join(tokens), encoding="utf-8")



if __name__ == "__main__":
    ensure_nltk()

    INPUT = "data/corpus_en.txt"
    OUT_STEM = "data/tokens_stem.txt"
    OUT_LEMMA = "data/tokens_lemma.txt"

    # Pipeline NLP
    text = load_text(INPUT)
    sentences = split_sentences(text)
    tokens = tokenize_words(sentences)
    tokens = drop_stopwords(tokens)
    tokens = drop_punctuation(tokens)
    tokens = to_lower_with_exceptions(tokens)

    # Stemming vs Lemmatization
    stemmed = stem(tokens)
    lemmatized = lemmatize(tokens)

    vocab_stem = sorted(set(flatten(stemmed)))
    vocab_lemma = sorted(set(flatten(lemmatized)))

    print("Vocab (stem)  :", vocab_stem)
    print("Vocab (lemma) :", vocab_lemma)
    print("Sizes -> stem:", len(vocab_stem), "| lemma:", len(vocab_lemma))

    # Export final
    export_tokens(flatten(stemmed), OUT_STEM)
    export_tokens(flatten(lemmatized), OUT_LEMMA)

    print("Export termine :", OUT_STEM, "et", OUT_LEMMA)
