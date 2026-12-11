import math
import re
import time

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
    return chromadb.EphemeralClient()


def create_collection(client, name, embedding_function=None):
    """Create a collection, using the default embedder when none is supplied."""
    if embedding_function is None:
        # Leave this argument out so Chroma uses its default embedder.
        return client.create_collection(name=name)
    return client.create_collection(name=name, embedding_function=embedding_function)


def add_words(collection, words):
    """Add each word as both its ID and document, as required by the PDF."""
    batch_size = get_client().get_max_batch_size()
    for start in range(0, len(words), batch_size):
        batch = words[start:start + batch_size]
        collection.add(ids=batch, documents=batch)


def chroma_search(collection, query_text, k):
    """Return the k nearest words to query_text using Chroma's own search."""
    count = collection.count()
    if k <= 0 or count == 0:
        return []

    results = collection.query(
        query_texts=[query_text],
        n_results=min(k, count),
        include=["documents"],
    )
    return results["documents"][0]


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
    """Show the vocabulary and default ChromaDB search for Part 1."""
    words = load_vocabulary()
    query_text = "financial"
    client = get_client()
    collection = create_collection(client, DEFAULT_COLLECTION)

    # Warm up the model before timing, since the first use may download it.
    add_words(collection, ["warmup"])
    client.delete_collection(DEFAULT_COLLECTION)
    collection = create_collection(client, DEFAULT_COLLECTION)

    start = time.perf_counter()
    add_words(collection, words)
    elapsed = time.perf_counter() - start

    print(f"ChromaDB version: {chromadb.__version__}")
    print(f"Vocabulary size: {len(words)}")
    print(f"Query: {query_text}")
    print(f"Default embedding and insertion: {elapsed:.3f} seconds")
    print("Top 10 nearest words:")
    for rank, word in enumerate(chroma_search(collection, query_text, 10), start=1):
        print(f"{rank}. {word}")


if __name__ == "__main__":
    main()
