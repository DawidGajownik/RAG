from pathlib import Path
from typing import Optional

from Index.chunk import Chunk


class Document:
    def __init__(self, path: Path, chunk_size: int, overlap: int) -> None:
        self.path = path
        self.content: Optional[str] = None
        self.lines: Optional[list[str]] = None
        self.chunks: list[Chunk] = []

        self.set_content()
        self.chunkize(chunk_size, overlap)

    def set_content(self) -> None:
        try:
            with self.path.open("r", encoding="utf-8", newline="") as f:
                self.content = f.read()
                self.lines = self.content.splitlines(keepends=True) if self.content else []
        except Exception:
            pass

    def get_lines(self) -> Optional[list[str]]:
        return self.lines

    def chunkize(self, chunk_size: int, overlap: int) -> None:
        if not self.lines:
            return

        current = Chunk(self.path, start=0)

        for line in self.lines:
            if len(line) <= chunk_size:
                while not current.can_fit(line, chunk_size) and not current.is_empty:
                    if current.has_divider():
                        rest = current.split_at_divider()
                        next_start = current.end
                        next_content = rest
                        is_py = True
                    else:
                        cur_overlap = overlap if (overlap + len(line) < chunk_size) else 0
                        next_start = max(0, current.end - cur_overlap)
                        next_content = current.get_overlap(cur_overlap)
                        is_py = False

                    self.chunks.append(current)
                    current = Chunk(
                        self.path,
                        start=next_start,
                        content=next_content,
                        python_chunk=is_py,
                    )

                stripped = line.lstrip()
                if current.filetype == '.py' and (stripped.startswith("class ") or (stripped.startswith("def ") and not current.is_empty)):
                    current.mark_divider()

                current.append(line)

            else:
                if not current.is_empty:
                    self.chunks.append(current)
                    pos_start = current.end
                else:
                    pos_start = current.start

                step = max(1, chunk_size - overlap)
                last_end = pos_start
                for pos in range(0, len(line), step):
                    piece = line[pos:pos + chunk_size]
                    long_chunk = Chunk(self.path, start=pos_start + pos, content=piece)
                    self.chunks.append(long_chunk)
                    last_end = long_chunk.end
                    if pos + chunk_size >= len(line):
                        break

                current = Chunk(self.path, start=last_end)

        if not current.is_empty and current.length <= chunk_size:
            self.chunks.append(current)
