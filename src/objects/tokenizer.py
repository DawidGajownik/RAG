import re
from collections import Counter
from typing import List, TYPE_CHECKING
from .token import Token
from tqdm import tqdm

if TYPE_CHECKING:
    from .chunk import Chunk

def _tokenize(
        text: str
)-> list[str]:
    """
    Divide string to tokens using by spaces, and camel case.
    """
    _CAMEL_1 = re.compile(r"([a-z0-9])([A-Z])")
    _CAMEL_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
    _TOKEN_RE = re.compile(r"[a-z0-9]+")
    text = _CAMEL_1.sub(r"\1 \2", text)
    text = _CAMEL_2.sub(r"\1 \2", text)
    return [
        w for w in _TOKEN_RE.findall(text.lower())
        if len(w) > 1
    ]

class Tokenizer:
    @classmethod
    def count_each_token(
            cls,
            chunks: List["Chunk"]
    ) -> List[Token]:
        """
        Counts each token for each chunk. Counter() is kind of Dict,
        but it also counts how many times element appears in collection.
        .most_common method sorts the collection.
        """
        doc_freq = Counter()

        for chunk in tqdm(
            chunks,
            desc="Counting token frequencies",
            unit=" chunk",
        ):
            if len(chunk.content) > 0:
                unique_words = set(_tokenize(chunk.content))
                doc_freq.update(unique_words)
            else:
                doc_freq.update(chunk.tokens.keys())
        return [Token(word, count, len(chunks)) for word, count in doc_freq.most_common()]

    @classmethod
    def count_tokens_for_chunk(
            cls,
            chunk: str,
            tokens: List[Token]
    ) -> List[Token]:
        """Counts how many times token appears in chunk."""
        token_map = {t.content: t for t in tokens}
        term_freq = Counter(_tokenize(chunk))
        chunk_tokens: List[Token] = []
        for content, tf in term_freq.most_common():
            if content in token_map:
                global_token = token_map[content]
                chunk_tokens.append(
                    Token(
                        content=content,
                        count=tf,
                        idf=global_token.idf)
                )
        return chunk_tokens
