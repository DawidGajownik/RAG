.PHONY: install index reindex run debug clean lint lint-strict

UV ?= uv
MAX_CHUNK_SIZE ?= 2000
ARGS ?=
LINK ?=

install:
	$(UV) sync

show:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m src show

api:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m src api

index:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE)

github:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE) --link $(LINK)

reindex:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m src reindex --max_chunk_size $(MAX_CHUNK_SIZE)

run:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m src $(ARGS)

debug:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m pdb -m src $(ARGS)

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type d \( -name ".mypy_cache" -o -name ".pytest_cache" -o -name ".ruff_cache" \) -prune -exec rm -rf {} +
	rm -rf build dist src/*.egg-info

lint:
	$(UV) run flake8 .
	$(UV) run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs