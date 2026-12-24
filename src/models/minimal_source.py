"""Model describing a character range within a source file."""

from pydantic import BaseModel


class MinimalSource(BaseModel):
    """Source location defined by file path and character indices."""

    file_path: str
    first_character_index: int
    last_character_index: int
