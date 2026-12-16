"""Core application entry point."""
import json
from pathlib import Path
from typing import Tuple, List
from uuid import uuid4
from Index import Chunk, ChunkManager, JsonUtils, LLM, Token
from Index.tokenizer import Tokenizer
import fire
from pydantic import BaseModel
from tqdm import tqdm
from models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion
)
from show_messages import (
    ANSWER_INTRO,
    ANSWER_PATH_DEFAULT,
    ANSWER_DIRECTORY_PROMPT,
    ANSWERED_DATASET_FILE_PROMPT,
    CONTINUE_PROMPT,
    DATASET_ANSWER_DIRECTORY,
    DATASET_ANSWER_START,
    DATASET_COMPLETE,
    DATASET_EVALUATION_START,
    DATASET_FILE_PROMPT,
    DATASET_INTRO,
    DATASET_SEARCH_DIRECTORY,
    DATASET_SEARCH_START,
    DATASET_WORKFLOWS,
    INDEXING_INTRO,
    INDEXING_OUTPUT_INFO,
    K_PROMPT,
    OUTPUT_PATH_PROMPT,
    QUESTION_DEFAULT,
    QUESTION_PROMPT,
    SEARCH_DIRECTORY_PROMPT,
    SEARCH_COMPLETE_PROMPT,
    SEARCH_INTRO,
    SEARCH_OUTPUT_INFO,
    SEARCH_PATH_DEFAULT,
)


def write_json(content: BaseModel, output_path) -> None:
    output_json = json.dumps(content.model_dump(), indent=2)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output_json, encoding="utf-8")


def index(max_chunk_size: int = 2000) -> None:
    if max_chunk_size > 2000:
        print("Max chunk size lowered to 2000")
    overlap = max(int(max_chunk_size / 4), 1)
    chunks = ChunkManager.files_to_chunks(min(max_chunk_size, 2000), overlap, "data/raw")
    tokens = Tokenizer.count_each_token([c.content for c in chunks])
    ChunkManager.set_tokens(tokens, chunks)
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    JsonUtils.save_dict_to_json(tokens, str(processed_dir / "tokens.json"))
    JsonUtils.save_dict_to_json(chunks, str(processed_dir / "chunks.json"))


def llm() -> None:
    print("llm")
    model = LLM(Token.from_json(), Chunk.from_json())
    while 1:
        model.get_prompt()
        matched_chunks = model.find_matches()
        big_prompt = model.build_prompt(matched_chunks)
        print(model.answer(big_prompt))


def answer(
    query: str,
    k: int = 5,
    output_path: str = (
        "data/output/search_results_and_answer/UnansweredQuestions/answer.json"
    ),
) -> None:
    model = LLM(Token.from_json(), Chunk.from_json())
    model.set_prompt(query)
    matched_chunks = model.find_matches(k = k)
    answer_result = MinimalAnswer(
        question_id=str(uuid4()),
        question=query,
        retrieved_sources=[
            chunk.to_minimal_source() for chunk in matched_chunks
        ],
        answer=model.answer(model.build_prompt(matched_chunks))
    )
    result = StudentSearchResultsAndAnswer(
        search_results=[answer_result],
        k=k
    )
    write_json(result, output_path)


def get_results(model: LLM, query: str, k: int, q_id: str | None = None) -> MinimalSearchResults:
    model.set_prompt(query)
    matched_chunks = model.find_matches(k = k)
    search_result = MinimalSearchResults(
        question_id=q_id if q_id else str(uuid4()),
        question=query,
        retrieved_sources=[
            chunk.to_minimal_source() for chunk in matched_chunks
        ],
    )
    return search_result


def search(
    query: str,
    k: int = 5,
    output_path: str = "data/output/search_results/UnansweredQuestions/search.json",
) -> None:
    model = LLM(Token.from_json(), Chunk.from_json())
    search_result = get_results(model, query, k)
    result = StudentSearchResults(
        search_results=[search_result],
        k=k
    )
    write_json(result, output_path)


def search_dataset(
    dataset_path: str,
    k: int,
    save_directory: str,
) -> None:
    model = LLM(Token.from_json(), Chunk.from_json())
    dataset = RagDataset.model_validate_json(Path(dataset_path).read_text(encoding="utf-8"))
    result = StudentSearchResults(
            search_results=[],
            k=k
        )
    for q in tqdm(
        dataset.rag_questions,
        desc="Searching questions",
        unit="question",
    ):
        search_result = get_results(model, q.question, k, q.question_id)
        result.search_results.append(search_result)
    write_json(result, Path(save_directory) / Path(dataset_path).name)

    
def answer_dataset(
    student_search_results_path: str,
    save_directory: str,
) -> None:
    model = LLM(Token.from_json(), Chunk.from_json())
    search_dataset = StudentSearchResults.model_validate_json(Path(student_search_results_path).read_text(encoding="utf-8"))
    answer_data = StudentSearchResultsAndAnswer(
        search_results=[],
        k=search_dataset.k,
    )
    for s in tqdm(
        search_dataset.search_results,
        desc="Generating answers",
        unit="question",
    ):
        model.set_prompt(s.question)
        answer_data.search_results.append(MinimalAnswer(
            question_id=s.question_id,
            question=s.question,
            retrieved_sources=s.retrieved_sources,
            answer=model.answer(model.build_prompt_2(s.retrieved_sources))
        ))
    write_json(answer_data, Path(save_directory) / Path(student_search_results_path).name)


def minimal_search_result_from_question_id(question_id: str, search_dataset: StudentSearchResults) -> MinimalSearchResults | None:
    for sr in search_dataset.search_results:
        if question_id == sr.question_id:
            return sr
    return None


def at_least_five_procent(source_a: MinimalSource, source_b: MinimalSource) -> bool:
    len_a = source_a.last_character_index - source_a.first_character_index
    len_b = source_b.last_character_index - source_b.first_character_index
    start = max(source_a.first_character_index, source_b.first_character_index)
    end = min(source_a.last_character_index, source_b.last_character_index)
    overlap = end - start
    union = len_a + len_b - overlap
    coverage = overlap / union if union > 0 else 0
    return coverage >= 0.05


def source_matches(source: MinimalSource, sources: List[MinimalSource]) -> List[int]:
    matches = []
    for i, s in enumerate(sources):
        if source.file_path == s.file_path:
            if at_least_five_procent(source, s):
                matches.append(i)
    return matches


def hot_or_not(
        msr: MinimalSearchResults, q: AnsweredQuestion | UnansweredQuestion, k: int
        ) -> Tuple[float, float, float, float, float]:
    matched_1: set[int] = set()
    matched_3: set[int] = set()
    matched_5: set[int] = set()
    matched_10: set[int] = set()
    matched: set[int] = set()
    for i, source in enumerate(msr.retrieved_sources, start=1):
        if q.__class__ == AnsweredQuestion:
            matches = source_matches(source, q.sources)
            if i == 1:
                matched_1.update(matches)
                matched_3.update(matches)
                matched_5.update(matches)
                matched_10.update(matches)
            elif i <= 3:
                matched_3.update(matches)
                matched_5.update(matches)
                matched_10.update(matches)
            elif i <= 5:
                matched_5.update(matches)
                matched_10.update(matches)
            elif i <= 10:
                matched_10.update(matches)
            if i <= k:
                matched.update(matches)
    total_sources = len(q.sources)
    return (
        len(matched_1) / total_sources,
        len(matched_3) / total_sources,
        len(matched_5) / total_sources,
        len(matched_10) / total_sources,
        len(matched) / total_sources,
    )


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
) -> None:
    search_dataset = StudentSearchResults.model_validate_json(Path(student_search_results_path).read_text(encoding="utf-8"))
    repo_dataset = RagDataset.model_validate_json(Path(dataset_path).read_text(encoding="utf-8"))
    matched_1 = 0.0
    matched_3 = 0.0
    matched_5 = 0.0
    matched_10 = 0.0
    matched = 0.0
    questions = [
        q for q in repo_dataset.rag_questions if isinstance(q, AnsweredQuestion) and q.sources and q.question_id
    ]
    if len(questions) < 1:
        print("No questions")
        return
    for q in questions:
        msr = minimal_search_result_from_question_id(q.question_id, search_dataset)
        if msr is not None:
            results = hot_or_not(msr, q, search_dataset.k)
            matched_1 += results[0]
            matched_3 += results[1]
            matched_5 += results[2]
            matched_10 += results[3]
            matched += results[4]
    print("Recall@1", matched_1/len(questions)) if search_dataset.k > 1 else None
    print("Recall@3", matched_3/len(questions)) if search_dataset.k > 3 else None
    print("Recall@5", matched_5/len(questions)) if search_dataset.k > 5 else None
    print("Recall@10", matched_10/len(questions)) if search_dataset.k > 10 else None
    print(f"Recall@{search_dataset.k}", matched/len(questions))


def show() -> None:
    def read_input(prompt: str) -> str:
        value = input(prompt)
        print("\033[1A\033[2K\r", end="", flush=True)
        return value

    def read_output_path(default: str) -> str:
        file_path = read_input(OUTPUT_PATH_PROMPT)
        if len(file_path.strip()) == 0:
            file_path = default
        if file_path.split(".")[-1] != "json":
            file_path += ".json"
        return file_path

    def read_path(prompt: str, name: str, default: str) -> str:
        value = read_input(prompt.format(name=name, default=default))
        return value.strip() or default

    def run_dataset_pipeline(
        name: str,
        unanswered_default: str,
        answered_default: str,
    ) -> None:
        unanswered_path = read_path(
            DATASET_FILE_PROMPT,
            name,
            unanswered_default,
        )
        answered_path = read_path(
            ANSWERED_DATASET_FILE_PROMPT,
            name,
            answered_default,
        )
        search_directory = read_path(
            SEARCH_DIRECTORY_PROMPT,
            name,
            DATASET_SEARCH_DIRECTORY,
        )
        answer_directory = read_path(
            ANSWER_DIRECTORY_PROMPT,
            name,
            DATASET_ANSWER_DIRECTORY,
        )

        print(DATASET_SEARCH_START.format(name=name))
        search_dataset(unanswered_path, k, search_directory)
        read_input(CONTINUE_PROMPT)
        print(DATASET_ANSWER_START.format(name=name))
        search_results_path = str(
            Path(search_directory) / Path(unanswered_path).name
        )
        answer_dataset(search_results_path, answer_directory)
        read_input(CONTINUE_PROMPT)
        print(DATASET_EVALUATION_START.format(name=name))
        evaluate(search_results_path, answered_path)
        print(DATASET_COMPLETE.format(name=name))

    print(INDEXING_INTRO)
    read_input(CONTINUE_PROMPT)
    index()
    print(INDEXING_OUTPUT_INFO)
    read_input(CONTINUE_PROMPT)
    print(SEARCH_INTRO)
    question = read_input(QUESTION_PROMPT)
    k = read_input(K_PROMPT)
    file_path = read_output_path(SEARCH_PATH_DEFAULT)
    if len(question.strip()) == 0:
        question = QUESTION_DEFAULT
    try:
        k = int(k)
    except ValueError:
        k = 5
    print(SEARCH_COMPLETE_PROMPT.format(k=k, question=question, file_path=file_path))
    read_input(CONTINUE_PROMPT)
    search(question, k, file_path)
    print(SEARCH_OUTPUT_INFO.format(file_path=file_path))
    read_input(CONTINUE_PROMPT)
    print(ANSWER_INTRO)
    file_path_answer = read_output_path(ANSWER_PATH_DEFAULT)
    answer(question, k, file_path_answer)

    print(DATASET_INTRO)
    for name, unanswered_path, answered_path in DATASET_WORKFLOWS:
        read_input(CONTINUE_PROMPT)
        run_dataset_pipeline(name, unanswered_path, answered_path)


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
        "show": show
    })
