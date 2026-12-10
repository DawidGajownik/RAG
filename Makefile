.PHONY: install index run debug clean lint lint-strict test

UV ?= uv
MAX_CHUNK_SIZE ?= 2000
ARGS ?=

install:
	$(UV) sync

index:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE)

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

lint-strict:
	$(UV) run flake8 .
	$(UV) run mypy . --strict

test:
	$(UV) run pytest
