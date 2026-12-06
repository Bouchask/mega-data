import html
import re
from functools import lru_cache
from pathlib import Path
from typing import Collection

import nltk
from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer


NLTK_DATA_DIR = Path(__file__).resolve().parent / "nltk_data"
if str(NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))


def _wordnet_pos(tag: str) -> str:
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
def _lemmatizer() -> WordNetLemmatizer:
    return WordNetLemmatizer()


def prepare_document(
    title: str,
    content: str,
    stopwords: Collection[str],
) -> str:
    text = f"{title or ''} {content or ''}"
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^A-Za-z]+", " ", text.lower())
    tokens = [token for token in text.split() if len(token) >= 2]
    tokens = [token for token in tokens if token not in stopwords]

    try:
        tagged_tokens = pos_tag(tokens)
        lemmatizer = _lemmatizer()
        return " ".join(
            lemmatizer.lemmatize(token, _wordnet_pos(tag))
            for token, tag in tagged_tokens
        )
    except LookupError as exc:
        raise RuntimeError(
            "Les ressources NLTK du modèle ne sont pas incluses dans le déploiement."
        ) from exc
