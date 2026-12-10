from collections import defaultdict
from pathlib import Path
from typing import List

from Index.chunk import Chunk

def get_files() -> list[Path]:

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
    return files

def verify_chunks_coverage(corpus_dir: Path, chunks: List[Chunk]) -> None:
    chunks_by_file = defaultdict(list)
    for chunk in chunks:
        chunks_by_file[Path(chunk.path)].append(chunk)

    files = [p for p in corpus_dir.rglob("*") if p.is_file()]
    missing_files = []
    files_with_gaps = []
    mismatched_content = []

    for file in files:
        try:
            with file.open("r", encoding="utf-8", newline="") as f:
                content = f.read()
        except Exception:
            continue

        if not content:
            continue

        file_chunks = chunks_by_file.get(file, [])
        if not file_chunks:
            missing_files.append(file)
            continue

        covered = [False] * len(content)

        for chunk in file_chunks:
            expected_slice = content[chunk.start:chunk.end]
            if chunk.content != expected_slice:
                mismatched_content.append((file, chunk.start, chunk.end))

            for i in range(max(0, chunk.start), min(len(content), chunk.end)):
                covered[i] = True

        if not all(covered):
            gaps = []
            gap_start = None
            for idx, is_cov in enumerate(covered):
                if not is_cov and gap_start is None:
                    gap_start = idx
                elif is_cov and gap_start is not None:
                    gaps.append((gap_start, idx))
                    gap_start = None
            if gap_start is not None:
                gaps.append((gap_start, len(content)))

            files_with_gaps.append((file, gaps))

    print(f"Sprawdzono plików w korpusie: {len(files)}")
    print(f"Całkowicie pominięte pliki (0 chunków): {len(missing_files)}")
    print(f"Pliki z brakującymi fragmentami (dziury): {len(files_with_gaps)}")
    print(f"Chunki z niezgodną treścią/indeksami: {len(mismatched_content)}")

    if files_with_gaps:
        print("\nPrzykładowe dziury (plik -> [(start, end)]):")
        for f, gaps in files_with_gaps[:5]:
            print(f"  {f}: {gaps}")

    if mismatched_content:
        print("\nPrzykładowe niezgodności treści z [start:end]:")
        for f, s, e in mismatched_content[:5]:
            print(f"  {f} [{s}:{e}]")

