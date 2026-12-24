.PHONY: install index reindex run debug clean lint show chat github

UV ?= uv
MAX_CHUNK_SIZE ?= 2000
ARGS ?=
LINK ?=

install:
	$(UV) sync

test:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m src test

show:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m src show

chat:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m src chat

index:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE)

github:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE) --link $(LINK)

run:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m src $(ARGS)

debug:
	TRITON_DEFAULT_FP_FUSION=1 $(UV) run python -m pdb -m src $(ARGS)

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type d \( -name ".mypy_cache" -o -name ".pytest_cache" -o -name ".ruff_cache" \) -prune -exec rm -rf {} +
	rm -rf build dist src/*.egg-info

lint:
	$(UV) run flake8 src
	$(UV) run mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs