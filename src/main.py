"""Core application entry point."""
import json
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from Index import Chunk, ChunkManager, JsonUtils, LLM, Token
from Index.tokenizer import Tokenizer
import fire
from tqdm import tqdm


def index(max_chunk_size: int = 2000) -> None:
    overlap = max(int(max_chunk_size / 4), 1)
    chunks = ChunkManager.files_to_chunks(max_chunk_size, overlap, "data/raw")
    tokens = Tokenizer.count_each_token([c.content for c in chunks])
    ChunkManager.set_tokens(tokens, chunks)
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    JsonUtils.save_dict_to_json(tokens, str(processed_dir / "tokens.json"))
    JsonUtils.save_dict_to_json(chunks, str(processed_dir / "chunks.json"))


def search(query: str, k: int = 5) -> None:
    print("search")


def llm() -> None:
    print("llm")
    model = LLM(Token.from_json(), Chunk.from_json())
    while 1:
        model.get_prompt()
        matched_chunks = model.find_matches()
        big_prompt = model.build_prompt(matched_chunks)
        print(model.answer(big_prompt))


def answer(query: str, k: int = 5) -> None:
    print(answer)


def search_dataset(
    dataset_path: str,
    k: int,
    save_directory: str,
) -> None:
    print("search_dataset")


def answer_dataset(
    student_search_results_path: str,
    save_directory: str,
) -> None:
    print("answer_dataset")


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
) -> None:
    print("evaluate")


def main() -> None:
    """Run the application."""
    fire.Fire({
        "index": index,
        "search": search,
        "llm": llm,
        "answer": answer,
        "search_dataset": search_dataset,
        "answer_dataset": answer_dataset,
        "evaluate": evaluate,
    })
