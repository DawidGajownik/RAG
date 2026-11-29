"""Core application entry point."""
import os
from pathlib import Path


def main() -> None:
    """Run the application."""
    corpus_dir = Path("vllm-0.10.1")

    skip_directories = {
        ".git",
        ".venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        "build",
        "dist",
        "node_modules",
        "site-packages",
        ".cache",
    }

    skip_extensions = {
        ".pyc", ".pyo", ".so", ".o", ".a", ".dll", ".dylib", ".pyd",
        ".bin", ".pt", ".pth", ".safetensors", ".onnx", ".engine",
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico",
        ".mp3", ".wav", ".ogg", ".mp4", ".mov", ".avi",
        ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
        ".pdf",
    }

    files: list[Path] = []
    for current_dir, directories, filenames in os.walk(corpus_dir):
        directories[:] = [
            directory
            for directory in directories
            if directory.lower() not in skip_directories
        ]
        files.extend(
            Path(current_dir) / filename
            for filename in filenames
            if Path(filename).suffix.lower() not in skip_extensions
        )

    print(f"Znaleziono {len(files)} plików")
    for path in files:
        with path.open("r", encoding="utf-8", newline="") as file:
            try:
                content = file.read()
            except UnicodeDecodeError:
                print("Exception")
            print(content)

    # model_name = "Qwen/Qwen3-0.6B"
    # tokenizer = cast(
    #     Qwen2TokenizerFast,
    #     AutoTokenizer.from_pretrained(model_name),
    # )
    # llm = cast(
    #     Qwen3ForCausalLM,
    #     AutoModelForCausalLM.from_pretrained(model_name, device_map="auto"),
    # )
    # prompt = input("Napisz coś, a ja odpowiem: ")+"\n"
    # inputs = tokenizer(prompt, return_tensors="pt").to(llm.device)
    #
    # outputs = llm.generate(
    #     **inputs,
    #     max_new_tokens=100,
    # )
    #
    # prompt_length = inputs["input_ids"].shape[1]
    # new_tokens = outputs[0][prompt_length:]
    # answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    # print(answer)
