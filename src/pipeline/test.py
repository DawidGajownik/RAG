from pathlib import Path
from huggingface_hub.utils import tqdm
from ..extras import Vector
from ..tools import Retriever, Chunker
from ..pipeline.evaluate import evaluate_test
from ..pipeline.retrieve import search_test

#  Params: k=15, k_rrf=60, bm25_w=0
#  Model                                                      | Set  |    R@1 |    R@3 |    R@5 |   R@10 |   R@15
#  --------------------------------------------------------------------------------------------------------------
#  minishlab/potion-base-8M                                   | code | 0.1313 | 0.2222 | 0.2525 | 0.3232 | 0.3939
#  --------------------------------------------------------------------------------------------------------------
#  minishlab/potion-base-8M                                   | docs | 0.2200 | 0.3600 | 0.4500 | 0.4900 | 0.5700
#  --------------------------------------------------------------------------------------------------------------
#  minishlab/potion-science-32M                               | code | 0.0909 | 0.1818 | 0.2323 | 0.3232 | 0.3535
#  --------------------------------------------------------------------------------------------------------------
#  minishlab/potion-science-32M                               | docs | 0.1600 | 0.3100 | 0.3900 | 0.4300 | 0.4900
#  --------------------------------------------------------------------------------------------------------------
#  minishlab/potion-code-16M-v2                               | code | 0.1515 | 0.2626 | 0.3434 | 0.3838 | 0.4444
#  --------------------------------------------------------------------------------------------------------------
#  minishlab/potion-code-16M-v2                               | docs | 0.1900 | 0.2900 | 0.3600 | 0.4700 | 0.4900
#  --------------------------------------------------------------------------------------------------------------
#  sentence-transformers/static-similarity-mrl-multilingual-v1| code | 0.1010 | 0.1515 | 0.2222 | 0.2727 | 0.3232
#  --------------------------------------------------------------------------------------------------------------
#  sentence-transformers/static-similarity-mrl-multilingual-v1| docs | 0.2500 | 0.3700 | 0.4200 | 0.4600 | 0.5000
#  --------------------------------------------------------------------------------------------------------------
#  sarthak1/codemalt                                          | code | 0.0909 | 0.1717 | 0.2020 | 0.2525 | 0.3030
#  --------------------------------------------------------------------------------------------------------------
#  sarthak1/codemalt                                          | docs | 0.1700 | 0.3700 | 0.4100 | 0.4700 | 0.5100
#  --------------------------------------------------------------------------------------------------------------
#  hotchpotch/bekko-static-embedding-v1                       | code | 0.1414 | 0.1919 | 0.2424 | 0.3232 | 0.3636
#  --------------------------------------------------------------------------------------------------------------
#  hotchpotch/bekko-static-embedding-v1                       | docs | 0.2400 | 0.3400 | 0.4000 | 0.4400 | 0.5100
#  --------------------------------------------------------------------------------------------------------------
#  minishlab/M2V_base_glove                                   | code | 0.0000 | 0.0202 | 0.0202 | 0.0303 | 0.0404
#  --------------------------------------------------------------------------------------------------------------
#  minishlab/M2V_base_glove                                   | docs | 0.1500 | 0.3100 | 0.4200 | 0.4900 | 0.5300
#  --------------------------------------------------------------------------------------------------------------
#  MarcGrumpyOlejak/sts-mrl-en-de-base-v1                     | code | 0.1515 | 0.2222 | 0.2727 | 0.3232 | 0.3636
#  --------------------------------------------------------------------------------------------------------------
#  MarcGrumpyOlejak/sts-mrl-en-de-base-v1                     | docs | 0.2500 | 0.3900 | 0.4200 | 0.4800 | 0.5100
#  --------------------------------------------------------------------------------------------------------------

MODELS = [
    "minishlab/potion-base-8M",
    "minishlab/potion-science-32M",
    "minishlab/potion-code-16M-v2",
    "sentence-transformers/static-similarity-mrl-multilingual-v1",
    "sarthak1/codemalt",
    "hotchpotch/bekko-static-embedding-v1",
    "minishlab/M2V_base_glove",
    "MarcGrumpyOlejak/sts-mrl-en-de-base-v1",
]

BEST = [
    MODELS[0],
    MODELS[2],
]


CODE_DATASET_PATH = "data/datasets/UnansweredQuestions/dataset_code_public.json"
SAVE_PATH = "data/output/search_results/UnansweredQuestions"
DOCS_DATASET_PATH = "data/datasets/UnansweredQuestions/dataset_docs_public.json"
CODE_ANSWERS = SAVE_PATH + "/dataset_code_public.json"
DOCS_ANSWERS = SAVE_PATH + "/dataset_docs_public.json"
ANSWERED_CODE = "data/datasets/AnsweredQuestions/dataset_code_public.json"
ANSWERED_DOCS = "data/datasets/AnsweredQuestions/dataset_docs_public.json"


def _set_content_to_chunks_objects(chunks):
    """Reading content for all unchanged chunks, and setting it to chunk objects."""
    file_contents: dict[str, str] = {}
    for chunk in chunks:
        source_path = chunk.path.as_posix()
        if source_path not in file_contents:
            with Path(source_path).open("r", encoding="utf-8", newline="") as file:
                file_contents[source_path] = file.read()
        chunk.content = file_contents[source_path][chunk.start:chunk.end]
    return chunks

def _fmt_scores(results: tuple[float | None, ...], bm25_w: float) -> str:
    scores = " | ".join(f"{val:.4f}" if val is not None else "   -  " for val in results)
    return f"{bm25_w:>6g} | {scores}"

def test() -> None:

    """Tester Function needed to check best rrf factor"""
    retriever = Retriever()
    k_rrf = 60
    k = 15
    #bm25_w = 0
    header = (
        f"{'Model':<58} | {'Set':<4} | {'BM25':>6} | {'R@1':>6} | {'R@3':>6} | "
        f"{'R@5':>6} | {'R@10':>6} | {f'R@{k}':>6}"
    )
    print(header)
    print("-" * len(header))
    chunks = _set_content_to_chunks_objects(Chunker.from_json())
    for model in BEST:
        vector = Vector(model)
        vector.index_test(chunks)
        for i in range(1, 30):
            bm25_w = i
            search_test(
                retriever, vector,
                CODE_DATASET_PATH, k, SAVE_PATH,
                k_rrf, bm25_w, 1.0,
            )
            results = evaluate_test(CODE_ANSWERS, ANSWERED_CODE)
            print(f"{model:<58} | {'code':<4} | {_fmt_scores(results, bm25_w)}")
            print("-" * len(header))

            search_test(
                retriever, vector,
                DOCS_DATASET_PATH, k, SAVE_PATH,
                k_rrf, bm25_w, 1.0,
            )
            results = evaluate_test(DOCS_ANSWERS, ANSWERED_DOCS)
            print(f"{model:<58} | {'docs':<4} | {_fmt_scores(results, bm25_w)}")
            print("-" * len(header))
