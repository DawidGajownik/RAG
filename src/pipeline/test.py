from ..extras import Vector
from ..tools import Retriever, Chunker
from ..pipeline.evaluate import evaluate
from ..pipeline.retrieve import search_test

MODELS = [
    "sentence-transformers/static-retrieval-mrl-en-v1",   # EN, trenowany pod retrieval
    "minishlab/potion-retrieval-32M",                     # EN, 32.3M, trenowany pod retrieval
    "minishlab/potion-base-32M",                          # EN, 32.3M, ogólny (z bge-base-en-v1.5)
    "minishlab/potion-base-8M",                           # EN, 7.56M, ultralekki
    "minishlab/potion-science-32M",                       # EN, 31.9M, teksty naukowe / techniczne
    "minishlab/potion-code-16M-v2",                       # kod / dokumentacja techniczna (16.2M)
    "sentence-transformers/static-similarity-mrl-multilingual-v1",  # wielojęzyczny
    "minishlab/potion-multilingual-128M",                 # wielojęzyczny (destylacja bge-m3)
]


CODE_DATASET_PATH = "data/datasets/UnansweredQuestions/dataset_code_public.json"
SAVE_PATH = "data/output/search_results/UnansweredQuestions"
DOCS_DATASET_PATH = "data/datasets/UnansweredQuestions/dataset_docs_public.json"
CODE_ANSWERS = SAVE_PATH + "/dataset_code_public.json"
DOCS_ANSWERS = SAVE_PATH + "/dataset_docs_public.json"
ANSWERED_CODE = "data/datasets/AnsweredQuestions/dataset_code_public.json"
ANSWERED_DOCS = "data/datasets/AnsweredQuestions/dataset_docs_public.json"
# 9.0
# kod k 60
# Recall@1 0.32323232323232326
# Recall@3 0.5656565656565656
# Recall@5 0.6565656565656566
# doc k 30
# Recall@1 0.58
# Recall@3 0.8
# Recall@5 0.86


def test() -> None:

    """Tester Function needed to check best rrf factor"""
    retriever = Retriever()
    for model in MODELS:
        vector = Vector(model)
        vectors = vector.index(Chunker.from_json())
        k_rrf = 60
        k = 5
        bm25_w = 1
        #for i in range(130,150):
        bm25_w = 5
        print(model)
        search_test(
            retriever, vector,
            CODE_DATASET_PATH, k, SAVE_PATH,
            k_rrf, bm25_w, 1.0,
            vectors
        )
        print("code")
        print(bm25_w)
        evaluate(CODE_ANSWERS, ANSWERED_CODE)
        search_test(
            retriever, vector,
            DOCS_DATASET_PATH, k, SAVE_PATH,
            k_rrf, bm25_w, 1.0,
            vectors
        )
        print("docs")
        evaluate(DOCS_ANSWERS, ANSWERED_DOCS)
