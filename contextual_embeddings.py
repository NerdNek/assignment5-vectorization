"""Compare isolated and contextual word vectors on a small meaning test."""
from pathlib import Path
import json
import re
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from Assignment5_Vectorization import (
    BagOfLetters, cosine_distance, ranked_retrieval,
)

MODEL_ID = 'google-bert/bert-base-uncased'
MODEL_REVISION = '86b5e0934494bd15c9632b12f734a8a67f723594'
OUTPUT_PATH = Path(__file__).resolve().parent / 'experiment_output' / 'contextual_comparison.json'

# Test sentences, separate from the article.
GROUPS = [
    ('bank', 'finance', [
        'She deposited her paycheck at the bank.',
        'The bank approved his mortgage application.',
        'He opened a savings account at the bank.',
    ], 'The bank offered me a loan for a new house.'),
    ('bank', 'river', [
        'They sat on the bank beside the flowing river.',
        'The fisherman stood on the muddy bank of the stream.',
        'Floodwater washed away the grassy bank.',
    ], 'We rested on the bank and watched the river flow.'),
    ('charge', 'payment', [
        'There is an extra charge for delivery.',
        'The hotel added a charge to the bill.',
        'The service charge costs ten dollars.',
    ], 'The restaurant included a charge for serving our meal.'),
    ('charge', 'electricity', [
        'The battery lost its electric charge overnight.',
        'The capacitor stores an electrical charge.',
        'A static charge built up on the balloon.',
    ], 'The device measures the electric charge stored in a battery.'),
    ('interest', 'finance', [
        'The loan has a high rate of interest.',
        'She earns interest on her savings account.',
        'The lender collects interest on borrowed money.',
    ], 'I paid interest on the money I borrowed from the lender.'),
    ('interest', 'curiosity', [
        'The child showed interest in learning astronomy.',
        'His interest in painting began during school.',
        'The museum sparked her interest in ancient history.',
    ], 'My interest in science makes me want to learn more.'),
    ('light', 'illumination', [
        'The lamp filled the room with light.',
        'Sunlight sent a beam of light through the window.',
        'We could see a bright light in the dark hallway.',
    ], 'The candle gave off enough light to see in the dark.'),
    ('light', 'weight', [
        'The empty suitcase was light enough to carry easily.',
        'This light jacket weighs very little.',
        'The package is surprisingly light for its size.',
    ], 'The bag feels light because it weighs only a few ounces.'),
]


def make_dataset():
    """Keep candidate sentences and query sentences separate."""
    candidates, queries = [], []
    for word, sense, sentences, query in GROUPS:
        label = f'{word}:{sense}'
        for sentence in sentences:
            candidates.append({'id': f'example_{len(candidates)}',
                               'word': word, 'sense': label, 'sentence': sentence})
        queries.append({'word': word, 'sense': label, 'sentence': query})
    assert not ({row['sentence'] for row in candidates}
                & {row['sentence'] for row in queries})
    return candidates, queries


def target_span(sentence, word):
    """Find one whole-word match."""
    matches = list(re.finditer(r'\b' + re.escape(word) + r'\b', sentence, re.I))
    if len(matches) != 1:
        raise ValueError(f'Expected one occurrence of {word!r}: {sentence}')
    return matches[0].span()


class ContextualWordEmbedder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_fast=True,
        )
        self.model = AutoModel.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_safetensors=True,
        ).to('cpu').eval()

    def encode(self, rows, contextual=True, batch_size=8):
        """Average the target word's final-layer subwords."""
        vectors = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            texts = [row['sentence'] if contextual else row['word'] for row in batch]
            # Locate the target before splitting the sentence into tokens.
            spans = [target_span(text, row['word']) for text, row in zip(texts, batch)]
            tokens = self.tokenizer(
                texts, padding=True, truncation=False,
                return_offsets_mapping=True, return_tensors='pt',
            )
            offsets = tokens.pop('offset_mapping')
            if tokens['input_ids'].shape[1] > self.model.config.max_position_embeddings:
                raise ValueError('Sentence exceeds the model context length')
            # Keep the model fixed; no training or gradients.
            with torch.inference_mode():
                hidden = self.model(**tokens).last_hidden_state
            for index, (left, right) in enumerate(spans):
                # Keep only the target word's subword tokens.
                positions = [j for j, (a, b) in enumerate(offsets[index].tolist())
                             if b > a and a < right and b > left]
                if not positions:
                    raise ValueError('Target word was not found after tokenization')
                # One vector per occurrence, even if the word has several pieces.
                vectors.append(hidden[index, positions].mean(dim=0).numpy())
        result = np.asarray(vectors, dtype=np.float64)
        if not np.isfinite(result).all():
            raise ValueError('Embedding contains non-finite values')
        return result


def evaluate(candidates, queries, candidate_vectors, query_vectors, k=3):
    """Relevance means the same target word and the same labeled meaning."""
    results = []
    for query, vector in zip(queries, query_vectors):
        # Use the assignment's exact cosine search for every method.
        ranking = ranked_retrieval(
            query['word'], candidate_vectors, lambda _: [vector], k,
            distance_function=cosine_distance,
        )
        hits = []
        for index, distance in ranking:
            candidate = candidates[index]
            hits.append({**candidate, 'cosine_similarity': 1.0 - distance,
                         'relevant': candidate['sense'] == query['sense']})
        correct = sum(hit['relevant'] for hit in hits)
        results.append({**query, 'correct_at_3': correct,
                        'precision_at_3': correct / k, 'hits': hits})
    return {'mean_precision_at_3': float(np.mean([r['precision_at_3'] for r in results])),
            'queries': results}


def run_experiment():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    candidates, queries = make_dataset()
    for row in candidates + queries:
        target_span(row['sentence'], row['word'])

    start = time.perf_counter()
    bert = ContextualWordEmbedder()
    load_seconds = time.perf_counter() - start
    bert.encode(candidates[:1])
    default = DefaultEmbeddingFunction()
    default([candidates[0]['word']])
    letters = BagOfLetters()
    methods = [
        ('Bag of Letters', lambda rows: np.asarray(letters([r['word'] for r in rows]))),
        ('Assignment default (word alone)', lambda rows: np.asarray(default([r['word'] for r in rows]))),
        ('BERT word alone', lambda rows: bert.encode(rows, contextual=False)),
        ('BERT in sentence', lambda rows: bert.encode(rows, contextual=True)),
    ]
    results = {}
    for name, encode in methods:
        start = time.perf_counter()
        candidate_vectors = encode(candidates)
        query_vectors = encode(queries)
        elapsed = time.perf_counter() - start
        result = evaluate(candidates, queries, candidate_vectors, query_vectors)
        result.update({'dimensions': int(candidate_vectors.shape[1]),
                       'embedding_seconds': elapsed,
                       'candidate_count': len(candidates), 'query_count': len(queries)})
        if name == 'BERT word alone':
            # The same word alone should give the same vector.
            for word in {r['word'] for r in candidates}:
                indexes = [i for i, r in enumerate(candidates) if r['word'] == word]
                assert np.allclose(candidate_vectors[indexes], candidate_vectors[indexes[0]])
        results[name] = result
    report = {
        'model': MODEL_ID, 'revision': MODEL_REVISION,
        'torch_version': torch.__version__,
        'device': 'cpu', 'threads': 4, 'k': 3,
        'bert_load_seconds': load_seconds,
        'dataset': 'Hand-written meaning test: 24 candidates, 8 separate queries',
        'candidates': candidates, 'methods': results,
    }
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    report = run_experiment()
    for name, result in report['methods'].items():
        print(f"{name}: mean P@3 = {result['mean_precision_at_3']:.3f}, "
              f"embedding = {result['embedding_seconds']:.3f}s")
    print(f'Results saved to {OUTPUT_PATH}')
