*This project has been created as part of the 42 curriculum by dgajowni.*

# RAG against the machine

## Description

This project implements a Retrieval-Augmented Generation (RAG) pipeline for a codebase. It indexes text and Python sources, retrieves relevant character ranges with lexical search, and uses Qwen/Qwen3-0.6B to answer questions grounded in the retrieved context.

## Instructions

Python 3.10 or newer, `uv`, and the provided `moulinette` executable are required.
Run these commands from the repository root. Build the index once before running
search or answer commands.

```bash
make install

# Indexing
make index MAX_CHUNK_SIZE=2000

# Single-query search and answer
make run ARGS='search "How do I configure the OpenAI server?" --k 5 --output_path data/output/search_results/single_search.json'
make run ARGS='answer "How do I configure the OpenAI server?" --k 5 --output_path data/output/search_results_and_answer/single_answer.json'

# Search the documentation dataset
make run ARGS='search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json --k 5 --save_directory data/output/search_results/UnansweredQuestions'

# Search and answer the documentation dataset
make run ARGS='answer_dataset --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --save_directory data/output/search_results_and_answer/UnansweredQuestions'

# Search the code dataset
make run ARGS='search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json --k 5 --save_directory data/output/search_results/UnansweredQuestions'

# Search and answer the code dataset
make run ARGS='answer_dataset --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json --save_directory data/output/search_results_and_answer/UnansweredQuestions'

# Evaluate code answers
make run ARGS='evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json'

# Evaluate docs answers
make run ARGS='evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json'

# If the supplied executable is named moulinette-ubuntu or moulinette-fedora,
# rename it to moulinette before running the evaluation commands below.
./moulinette evaluate_student_search_results data/output/search_results/UnansweredQuestions/dataset_docs_public.json data/datasets/AnsweredQuestions/dataset_docs_public.json --k 5 --max_context_length 2000
./moulinette evaluate_student_search_results data/output/search_results/UnansweredQuestions/dataset_code_public.json data/datasets/AnsweredQuestions/dataset_code_public.json --k 5 --max_context_length 2000
```

Available Make rules:

- `make install`: create the environment and sync dependencies.
- `make index`: build the index (`MAX_CHUNK_SIZE` defaults to 2000).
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

The project meets the retrieval thresholds when Recall@5 is at least 80% on
documentation questions and at least 50% on code questions. Recall is measured
against the answered datasets by overlap-aware source matching; the official score
is produced by Moulinette.

The performance targets are to index the corpus in at most five minutes and retrieve
results for 200 questions in at most 90 seconds on the target environment.

## Design decisions

Qwen/Qwen3-0.6B is the default generator. Inference uses NVIDIA CUDA or AMD ROCm through PyTorch when available. On Linux systems with an AMD GPU but no ROCm-enabled PyTorch, it uses the Vulkan-enabled `llama.cpp` backend and the official Q8 GGUF of the same model; if GPU inference cannot load, it falls back to CPU. The Vulkan Python wheel is installed with the project dependencies, and the model file is downloaded from Hugging Face on first use. Pydantic models validate stage boundaries, and JSON outputs follow the subject's search and answer schemas. Paths are kept relative to the project root and are never rewritten at index time.

## Challenges faced

The implementation must balance chunk size, retrieval recall, character-span accuracy, model context limits, and runtime. Chunk boundaries therefore remain configurable and source offsets are validated before output.

## Example usage

The Instructions section above provides the complete ordered workflow, from single
queries through dataset processing and final Moulinette evaluation.

## Resources

- [42 RAG against the machine subject](en.subject.pdf)
- [Scikit-learn TF-IDF documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [Qwen documentation](https://qwen.readthedocs.io/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [Python Fire](https://github.com/google/python-fire)

AI was used to scaffold configuration and project documentation and to assist with repetitive setup. All generated implementation and configuration should be reviewed and tested by the project author.
