import html
import re
from functools import lru_cache

import nltk
from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from pyspark.ml.feature import StopWordsRemover


def _wordnet_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


@lru_cache(maxsize=1)
def english_stopwords():
    return frozenset(StopWordsRemover.loadDefaultStopWords("english"))


def prepare_document(title, content):
    text = "{} {}".format(title or "", content or "")
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^A-Za-z]+", " ", text.lower())
    tokens = [token for token in text.split() if len(token) >= 2]
    stopwords = english_stopwords()
    tokens = [token for token in tokens if token not in stopwords]

    try:
        tagged_tokens = pos_tag(tokens)
        lemmatizer = WordNetLemmatizer()
        return " ".join(
            lemmatizer.lemmatize(token, _wordnet_pos(tag))
            for token, tag in tagged_tokens
        )
    except LookupError as exc:
        raise RuntimeError(
            "Ressources NLTK manquantes. Lancez le telechargement indique "
            "dans app/README.md, puis redemarrez le backend."
        ) from exc
