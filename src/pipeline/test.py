from ..extras import Vector
from ..tools import Retriever
from ..pipeline.evaluate import evaluate
from ..pipeline.retrieve import search_test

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
    vector = Vector()
    k_rrf = 60
    k = 5
    bm25_w = 9

    print(k_rrf)
    search_test(
        retriever, vector,
        CODE_DATASET_PATH, k, SAVE_PATH,
        k_rrf, bm25_w, 1.0
    )
    print("code")
    evaluate(CODE_ANSWERS, ANSWERED_CODE)
    search_test(
        retriever, vector,
        DOCS_DATASET_PATH, k, SAVE_PATH,
        k_rrf, bm25_w, 1.0
    )
    print("docs")
    evaluate(DOCS_ANSWERS, ANSWERED_DOCS)
