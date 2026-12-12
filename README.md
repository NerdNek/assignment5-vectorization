# Assignment 5: Vectors and Vector Databases

CECS 429/529: Search Engine Technology. Group assignment, due December 11, 2026.

## Current status

Parts 0-3 are implemented in the supplied starter file. The demo compares ChromaDB's default embedding with Bag of Letters, then compares exact squared L2, exact cosine distance, and ChromaDB search for `financial`. It also searches `bank` and `silent` and shows the anagram limitation using `listen` and `silent`. An executed demo/report notebook and PDF write-up are available locally, including a short optional contextual comparison. The video still needs to be recorded and uploaded or linked.

## Files

- `Assignment5_Vectorization.py`: supplied starter file with Parts 0-3 and the demo implemented.
- `Assignment 5.pdf`: full assignment specification; use this for the detailed requirements.
- `ny_article.txt`: supplied `ny_article-1.txt`, renamed to match `ARTICLE_PATH`; contents unchanged.
- `pyproject.toml`, `uv.lock`, `.python-version`: Python and dependency setup.
- `sample_output.txt`: captured output from the completed demo on 2,000 article words.

The lecture PDFs are reference materials and are not required to run this assignment.

## Recreate the environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the repository root:

```sh
uv sync --locked
uv run --locked python -c "import chromadb, numpy; print('ChromaDB:', chromadb.__version__); print('NumPy:', numpy.__version__)"
uv run --locked python Assignment5_Vectorization.py
```

The environment uses Python 3.11, ChromaDB 1.5.9, and NumPy 2.4.6. `uv.lock` records the resolved dependency versions. The PDF says to use the ChromaDB version listed in the skeleton, but the supplied skeleton has no version pin. These versions are the setup baseline, not a version requirement from the instructor. Confirm any separately announced course version before implementation.

An internet connection is needed to install dependencies. Once the default embedding function is implemented and called, its first use also downloads a model. Time a subsequent run with `time.perf_counter()` so the model download is excluded. The assignment uses an in-memory ChromaDB client; no server or API key is required.

## Completed demo sample

See [sample_output.txt](sample_output.txt) for the full comparison. The completed run measured 17.595 seconds for default embedding and insertion and 0.131 seconds for Bag of Letters. Exact L2 and ChromaDB shared 9 of the top 10 words; the differing words had tied L2 distances. Timings and tie ordering may vary between runs.

## Earlier Part 1 sample run

Verified locally with ChromaDB 1.5.9 and the first 2,000 unique words. After a separate model warm-up, embedding and insertion took 18.230 seconds. Timing depends on the machine; the demo measures it again each run.

For `financial`, the top 10 results were: `financial`, `funds`, `banking`, `cash`, `fund`, `fund,`, `investments`, `wealth`, `investor`, and `investor,`.

## Required implementation

### Part 0: Article vocabulary

Implement `load_vocabulary(path, max_words)`. Lowercase and split on whitespace, preserve punctuation, remove duplicates while retaining first-appearance order, and optionally limit the number of unique words.

### Part 1: ChromaDB default embedding

Implement `get_client`, `create_collection`, `add_words`, and `chroma_search`. Use an in-memory client and a collection with ChromaDB's default embedding function. Distinguish omitting the embedding-function argument from explicitly passing `None`. Add words in batches within `client.get_max_batch_size()`, measure ingestion time, and retrieve k nearest neighbors. Choose a query and keep it consistent across comparisons.

### Part 2: Bag of Letters

Implement `BagOfLetters.__call__` to produce 26 letter-count dimensions (a through z) for each input string, ignoring other characters. Keep the provided `name()` method. Create a second collection with this embedder, add the same vocabulary, measure its ingestion time, and compare its search results against the default embedder. Include queries that share letters without meaning and queries that share meaning without letters.

### Part 3: Exact search and distance comparison

Implement `load_all_vectors` to return embeddings and corresponding documents in the same order, explicitly requesting embeddings. Implement `squared_l2_distance` and `ranked_retrieval`: embed the query with the same embedder as the stored vectors, compare against every vector, sort, and return `(index, distance)` tuples. Add the PDF-required `cosine_distance` and optional `distance_function` argument to ranked retrieval. Compare the top 10 results under squared L2 and cosine distance, then compare exact search with ChromaDB search on the Bag of Letters collection. Discuss HNSW, ties, and the cost of exhaustive search at scale.

## Differences between the PDF and starter

- The PDF, Part 1 step 3, says to use each word as its ID. The original starter docstring instead said `word_0`, `word_1`, etc. The implementation follows the PDF and uses words as IDs; the original starter remains available in the initial commit.
- The PDF requires `cosine_distance` and a distance-function option for `ranked_retrieval`; both have been added to the supplied starter.
- The starter includes city dataset constants, but the supplied PDF has no required city task and no city data was supplied. They remain unchanged in the starter.

## Search behavior

`load_all_vectors` returns `(vectors, documents)` in matching order. `ranked_retrieval` returns `(index, distance)` pairs and breaks equal-distance ties by row index. ChromaDB can return a different order for ties. The exact search accepts an optional `distance_function`, defaulting to squared L2.

Bag of Letters counts lowercase a-z and ignores all other characters. For cosine distance, two zero vectors have distance 0 and a zero vector paired with a nonzero vector has distance 1. This is an explicit convention because cosine is undefined for zero vectors. Both distance functions reject vectors of different lengths.

The demo removes its two in-memory collections after running. Timing includes embedding and insertion, after warming up the default model. The default 2,000-word limit keeps execution manageable.

## Submission checklist

Submit one ZIP containing the completed Python file and a PDF write-up. Upload the video with the submission or link it in the write-up.

- Implement all functions required in Parts 0-3, including cosine distance.
- Record the chosen `query_text` and ChromaDB version at the top of the write-up.
- Answer Part 1 steps 2, 3, and 4a: default embedding behavior, ingestion timing, and nearest neighbors versus exact matches.
- Answer Part 2 steps 1a, 1b, 2a, and 2b: N-gram interpretation, Bag of Letters limitations, timings, and embedding comparisons.
- Answer the Part 3 reading questions: the effect of vector magnitude and why squared L2 can skip the square root.
- Answer Part 3 steps 4a, 5, and 6: cosine versus squared L2 rankings, ChromaDB versus exact search, and scaling tradeoffs.
- Include relevant output or screenshots and any optional experiments completed.
- Record a 5-8 minute video showing the same query in both collections, exact search with squared L2 and cosine distance, and comparison with ChromaDB search.

## Other techniques

Complete the required default embedding, Bag of Letters, squared L2, and cosine comparisons first. Additional techniques can be documented as extra experiments; the supplied PDF does not authorize replacing its required methods. Confirm with the instructor if you want to substitute a different approach.

## Sharing

This repository is public. Share https://github.com/NerdNek/assignment5-vectorization with the professor; no GitHub invitation is needed to view or clone it.

## Notebook demo and report

Open `Assignment5_Demo_Report.ipynb` in VS Code, select the project's `.venv` kernel, and run all cells. It imports the assignment Python file and includes the numbered answers and measured output. A short contextual word comparison follows Part 3.

```sh
uv sync --locked --group experiment
uv run --group experiment jupyter nbconvert --to notebook --execute --inplace Assignment5_Demo_Report.ipynb
uv run python export_report.py
```

The PDF is written to `output/pdf/Assignment5_Report.pdf`. The export includes answers and output; use the notebook to show the code during the demo. Add your video link in the first Markdown cell before the final export, or upload the video separately. Submit the required Python file and PDF in a ZIP.

The Part 1 step 2 check records version-specific behavior: in ChromaDB 1.5.9, explicitly passing `embedding_function=None` still permits text insertion through a configuration/schema embedding fallback. The assignment wrapper omits the argument when using the default.

## Contextual word comparison (experiment)

The optional work is also on the [experiment branch](https://github.com/NerdNek/assignment5-vectorization/tree/experiment). Only the notebook is included on `main`, where its extra section displays saved results. The helper and experiment dependencies stay on `experiment`. The baseline Python file remains unchanged.

`Assignment5_Demo_Report.ipynb` includes a short extra section comparing Bag of Letters, the assignment default embedder, BERT on a word alone, and BERT on the same word in its sentence. It imports `contextual_embeddings.py`; the required assignment file is unchanged.

```sh
uv sync --locked --group experiment
uv run --group experiment jupyter nbconvert --to notebook --execute --inplace Assignment5_Demo_Report.ipynb
```

Select `.venv` as the notebook kernel in VS Code. The first run downloads the pinned `google-bert/bert-base-uncased` model. Inference uses CPU and evaluation mode. The target vector is the average of its final-layer subword vectors, located using tokenizer character offsets.

The test has 24 hand-written candidate sentences and 8 separate queries covering two meanings each of `bank`, `charge`, `interest`, and `light`. All methods use exact cosine search from the assignment. The score is precision at 3 for the labeled meaning; the labels are not model inputs. Outputs are saved to `experiment_output/contextual_comparison.json`.

This is a small meaning test, not a benchmark on the NYT article. The word-only methods cannot distinguish meanings of the same word; row-order tie handling affects their scores. The main controlled comparison is BERT alone versus BERT in context.
