*This project has been created as part of the 42 curriculum by DawidGajownik.*

# RAG against the machine

## Description

This project implements a Retrieval-Augmented Generation (RAG) pipeline for a codebase. It indexes text and Python sources, retrieves relevant character ranges with lexical search, and uses Qwen/Qwen3-0.6B to answer questions grounded in the retrieved context.

## Instructions

Python 3.10 or newer and `uv` are required.

```bash
make install
uv run python -m src index --max_chunk_size 2000
uv run python -m src search "How do I configure the OpenAI server?" --k 5
uv run python -m src answer "How do I configure the OpenAI server?" --k 5
```

Available Make rules:

- `make install`: create the environment and sync dependencies.
- `make run`: run the application.
- `make debug`: run it through Python's debugger.
- `make clean`: remove caches and build artifacts.
- `make lint`: run the required flake8 and mypy checks.
- `make lint-strict`: run strict mypy checks.

## System architecture

The pipeline has four stages: corpus indexing, lexical retrieval, context augmentation, and answer generation. The indexer persists chunk metadata and a TF-IDF/BM25 index under `data/processed/`. Retrieval returns exact project-relative file paths and character ranges.

## Chunking strategy

Python sources will use syntax-aware function and class boundaries where possible, with fixed-size fallback chunks. Markdown and plain text will use configurable fixed-size chunks with overlap. Every chunk will be at most `--max_chunk_size` characters.

## Retrieval method

The mandatory retrieval method is lexical ranking. TF-IDF or BM25 is used to rank chunks for a query, while source paths and character offsets remain traceable to the original corpus.

## Performance analysis

Indexing should be completed in fewer than five minutes, and retrieval for 200 questions should take fewer than 90 seconds on the target environment. Recall@k is measured against the provided answered datasets by overlap-aware source matching.

## Design decisions

Qwen/Qwen3-0.6B is the default generator. Pydantic models validate stage boundaries, and JSON outputs follow the subject's search and answer schemas. Paths are kept relative to the project root and are never rewritten at index time.

## Challenges faced

The implementation must balance chunk size, retrieval recall, character-span accuracy, model context limits, and runtime. Chunk boundaries therefore remain configurable and source offsets are validated before output.

## Example usage

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions

uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

## Resources

- [42 RAG against the machine subject](en.subject.pdf)
- [Scikit-learn TF-IDF documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [Qwen documentation](https://qwen.readthedocs.io/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [Python Fire](https://github.com/google/python-fire)

AI was used to scaffold configuration and project documentation and to assist with repetitive setup. All generated implementation and configuration should be reviewed and tested by the project author.
