import re
from collections import Counter
from typing import List

from Index.token import Token
from tqdm import tqdm

_CAMEL_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOP_WORDS = {
    "self", "cls", "return", "none", "true", "false", "import", "from",
    "def", "class", "if", "else", "elif", "for", "while", "try", "except",
    "with", "as", "pass", "raise", "in", "is", "not", "and", "or",
    "str", "int", "float", "bool", "list", "dict", "tuple", "set",
    "any", "optional", "union", "callable", "args", "kwargs",
    "the", "to", "of", "in", "for", "on", "with", "at", "by", "this", "that", "is", "are", "how", "does", "what"
}

class Tokenizer:
    @classmethod
    def tokenize(cls, text: str) -> list[str]:
        text = _CAMEL_1.sub(r"\1 \2", text)
        text = _CAMEL_2.sub(r"\1 \2", text)
        return [
            w for w in _TOKEN_RE.findall(text.lower())
            if len(w) > 1
        ]
    @classmethod
    def count_each_token(cls, chunks: List["Chunk"]) -> List[Token]:
        doc_freq = Counter()

        for chunk in tqdm(chunks, desc="Counting token frequencies", unit="chunk"):
            if len(chunk.content) > 0:
                unique_words = set(cls.tokenize(chunk.content))
                doc_freq.update(unique_words)
            else:
                doc_freq.update(
                    t["content"]
                        for t in chunk.tokens
                        if isinstance(t, dict) and isinstance(t.get("content"), str)
                )
        return [Token(word, count, len(chunks)) for word, count in doc_freq.most_common()]

    @classmethod
    def count_tokens_for_chunk(
        cls, chunk: str, tokens: List[Token] | dict[str, Token]
    ) -> List[Token]:

        token_map = (
            tokens if isinstance(tokens, dict) else {t.content: t for t in tokens}
        )

        term_freq = Counter(cls.tokenize(chunk))

        chunk_tokens: List[Token] = []
        for content, tf in term_freq.most_common():
            if content in token_map:
                global_token = token_map[content]
                chunk_tokens.append(
                    Token(content=content, count=tf, idf=global_token.idf)
                )

        return chunk_tokens
