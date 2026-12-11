import math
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
        """Return one 26-dimension vector for each string in input."""
        embeddings = []
        for text in input:
            counts = [0.0] * 26
            for letter in text.lower():
                # Only count a-z; punctuation and numbers do not affect the vector.
                if "a" <= letter <= "z":
                    counts[ord(letter) - ord("a")] += 1.0
            embeddings.append(counts)
        return embeddings

    @staticmethod
    def name():
        return "bag_of_letters"


# ---------------------------------------------------------------------------
# Part 3: Exact search
def load_all_vectors(collection):
    """Return vectors and their documents as two lists in matching order."""
    records = collection.get(include=["embeddings", "documents"])
    embeddings = records["embeddings"]
    vectors = [] if embeddings is None else embeddings.tolist()
    return vectors, records["documents"]


def squared_l2_distance(vector_a, vector_b):
    """Return the squared L2 distance between two vectors."""
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError("Vectors must be one-dimensional and the same length")
    return float(np.sum((a - b) ** 2))


def cosine_distance(vector_a, vector_b):
    """Return cosine distance; two zero vectors have distance 0, one has 1."""
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError("Vectors must be one-dimensional and the same length")

    length_a = math.sqrt(float(np.dot(a, a)))
    length_b = math.sqrt(float(np.dot(b, b)))
    # A word with no a-z letters produces a zero vector.
    if length_a == 0 or length_b == 0:
        return 0.0 if length_a == length_b else 1.0

    similarity = float(np.dot(a, b)) / (length_a * length_b)
    return 1.0 - max(-1.0, min(1.0, similarity))


def ranked_retrieval(query_text, data_vectors, embedding_function, k,
                     distance_function=squared_l2_distance):
    """Return the k closest (index, distance) pairs, closest first."""
    if k <= 0 or len(data_vectors) == 0:
        return []

    query_vector = embedding_function([query_text])[0]
    distances = [
        (index, distance_function(query_vector, vector))
        for index, vector in enumerate(data_vectors)
    ]
    # Sorting by index as well gives ties a consistent order.
    distances.sort(key=lambda result: (result[1], result[0]))
    return distances[:k]


# ---------------------------------------------------------------------------
# Main for demo prints here
def main():
    """Show the required embedding and search comparisons for the demo."""
    words = load_vocabulary()
    query_text = "financial"
    k = 10
    client = get_client()
    embedder = BagOfLetters()
    default_collection = create_collection(client, DEFAULT_COLLECTION)

    # Warm up the model before timing, since the first use may download it.
    add_words(default_collection, ["warmup"])
    client.delete_collection(DEFAULT_COLLECTION)
    default_collection = create_collection(client, DEFAULT_COLLECTION)
    custom_collection = create_collection(client, CUSTOM_COLLECTION, embedder)

    try:
        start = time.perf_counter()
        add_words(default_collection, words)
        default_elapsed = time.perf_counter() - start

        start = time.perf_counter()
        add_words(custom_collection, words)
        custom_elapsed = time.perf_counter() - start

        print(f"ChromaDB version: {chromadb.__version__}")
        print(f"Vocabulary size: {len(words)}")
        print(f"Chosen query: {query_text}")
        print(f"Default embedding and insertion: {default_elapsed:.3f} seconds")
        print(f"Bag of Letters embedding and insertion: {custom_elapsed:.3f} seconds")

        print("\nPart 2: ChromaDB search with both embedding functions")
        for query in [query_text, "bank", "silent"]:
            default_words = chroma_search(default_collection, query, k)
            custom_words = chroma_search(custom_collection, query, k)
            print(f"\nQuery: {query}")
            print(f"{'Rank':<6}{'Default':<28}Bag of Letters")
            for index, (default_word, custom_word) in enumerate(
                zip(default_words, custom_words), start=1
            ):
                print(f"{index:<6}{default_word:<28}{custom_word}")

        print("\nBag of Letters gives 'listen' and 'silent' the same vector:",
              bool(np.array_equal(*embedder(["listen", "silent"]))))

        vectors, documents = load_all_vectors(custom_collection)
        l2_results = ranked_retrieval(query_text, vectors, embedder, k)
        cosine_results = ranked_retrieval(
            query_text, vectors, embedder, k, distance_function=cosine_distance
        )
        chroma_words = chroma_search(custom_collection, query_text, k)
        print(f"\nPart 3: search comparison for '{query_text}'")
        print(f"{'Rank':<6}{'Exact squared L2':<32}{'Exact cosine':<32}ChromaDB L2")
        for rank, (l2_result, cosine_result, chroma_word) in enumerate(
            zip(l2_results, cosine_results, chroma_words), start=1
        ):
            l2_index, l2_distance = l2_result
            cosine_index, cosine_value = cosine_result
            l2_label = f"{documents[l2_index]} ({l2_distance:.3f})"
            cosine_label = f"{documents[cosine_index]} ({cosine_value:.3f})"
            print(f"{rank:<6}{l2_label:<32}{cosine_label:<32}{chroma_word}")

        exact_words = {documents[index] for index, _ in l2_results}
        overlap = len(exact_words.intersection(chroma_words))
        print(f"\nExact L2 / ChromaDB top-{k} overlap: {overlap}/{len(l2_results)}")
        print("Exact search checks every vector; ChromaDB uses an approximate index.")
        print("Equal distances can also produce different ordering at the cutoff.")
    finally:
        client.delete_collection(DEFAULT_COLLECTION)
        client.delete_collection(CUSTOM_COLLECTION)


if __name__ == "__main__":
    main()
