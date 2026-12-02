"""Step 2 - Text cleaning shared by training AND the web app (must be identical)."""
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_stemmer = PorterStemmer()
# keep negations/urgency words, they carry meaning for incidents
STOPWORDS = set(ENGLISH_STOP_WORDS) - {"no", "not", "cannot", "all", "many", "few", "critical"}


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)          # drop numbers, punctuation, symbols
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return " ".join(_stemmer.stem(t) for t in tokens)
