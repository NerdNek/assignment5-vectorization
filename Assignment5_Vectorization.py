import math
import re

import chromadb
import numpy as np

# ---------------------------------------------------------------------------
# Configuration

ARTICLE_PATH = "ny_article.txt"
DEFAULT_COLLECTION = "ny_article_default"
CUSTOM_COLLECTION = "ny_article_bag_of_letters"
CITIES_TRAIN_PATH = "train"
CITIES_VAL_PATH = "val"
CITIES_COLLECTION = "cities"
MAX_WORDS = 2000 # optionally consider using this to cap execution time
MAX_CITIES = 100  # optionally consider using this to cap execution time


# ---------------------------------------------------------------------------
# Part 0: Loading and tokenizing the New York Times article
def load_vocabulary(path=ARTICLE_PATH, max_words=MAX_WORDS):
    """Return unique lowercase words in first-appearance order.

    Use max_words=None to return the full vocabulary.
    """
    if max_words is not None and max_words < 0:
        raise ValueError("max_words must be nonnegative or None")

    with open(path, "r", encoding="utf-8") as article:
        # Split on whitespace so punctuation stays with each word.
        words = article.read().lower().split()

    # Keep the first occurrence of each word in its original order.
    vocabulary = list(dict.fromkeys(words))
    return vocabulary if max_words is None else vocabulary[:max_words]


# ---------------------------------------------------------------------------
# Part 1: ChromaDB (default embedder)
def get_client():
    """Return an in-memory ChromaDB client (chromadb.EphemeralClient)."""
    return


def create_collection(client, name, embedding_function=None):
    """Create and return a collection called name."""
    return


def add_words(collection, words):
    """Add each word to the collection with ids "word_0", "word_1", etc."""
    return


def chroma_search(collection, query_text, k):
    """Return the k nearest words to query_text using Chroma's own search."""
    return


# ---------------------------------------------------------------------------
# Part 2: Custom embedder (bag of letters)

class BagOfLetters(chromadb.EmbeddingFunction):
    """Embed a word as 26 letter counts, e.g. "bee" -> [0, 1, 0, 0, 2, 0, ...].
        This extends chromadb.EmbeddingFunction to allow implementation into a ChromaDB collection"""

    def __init__(self):
        """Intentionally left blank, no action needed here"""
        pass

    def __call__(self, input):
        """ Return one 26-dimension vector for each string in input"""
        return

    @staticmethod
    def name():
        return "bag_of_letters"


# ---------------------------------------------------------------------------
# Part 3: Exact search
def load_all_vectors(collection):
    """Pull all of the collection's vectors out of ChromaDB.
    """
    return


def squared_l2_distance(vector_a, vector_b):
    """Return the squared L2 distance between two vectors."""
    return


def ranked_retrieval(query_text, data_vectors, embedding_function, k):
    """Return the k closest rows of data_vectors as (row, distance), closest first."""
    return


# ---------------------------------------------------------------------------
# Main for demo prints here
def main():
    """Summary of the different parts, print each step to show output in your video"""
    return


if __name__ == "__main__":
    main()
