"""Text shown by the interactive walkthrough."""

INDEXING_INTRO = (
    "First step - chunking and indexing.\n\n"
    "Program will take whole repository stored in data/raw and will cut it "
    "to chunks with maximal size of 2000 characters, it will also collect "
    "every word (token) and will give it idf factor consistent with the "
    "BM25 algorithm. Output will be saved in data/processed"
)
INDEXING_OUTPUT_INFO = (
    "\nThe index is saved in data/processed. Chunk metadata is stored in "
    "data/processed/chunks, with one file per source file. The global token "
    "IDF values are stored in data/processed/tokens.json. Together, these "
    "files let the search stage retrieve exact source ranges for a query."
)
SEARCH_INTRO = (
    "\nNext thing is searching for matching sources for given query. "
    "You can ask your question or leave it to program."
)
QUESTION_PROMPT = "Question (leave blank to use the example question)"
K_PROMPT = (
    "Number of sources to retrieve"
)
OUTPUT_PATH_PROMPT = (
    "Output JSON path"
)
SEARCH_OUTPUT_INFO = "Search results saved to \"{file_path}\"."
DATASET_INTRO = (
    "Next, we will process the unanswered-question datasets: retrieve "
    "sources, generate answers, and evaluate retrieval against the matching "
    "answered-question datasets."
)
DATASET_FILE_PROMPT = "Path to the {name} unanswered dataset"
ANSWERED_DATASET_FILE_PROMPT = (
    "Path to the {name} answered dataset for evaluation"
)
SEARCH_DIRECTORY_PROMPT = (
    "Directory for {name} search results"
)
ANSWER_DIRECTORY_PROMPT = (
    "Directory for {name} generated answers"
)
DATASET_SEARCH_START = "Searching the {name} dataset..."
DATASET_ANSWER_START = "Generating answers for the {name} dataset..."
DATASET_EVALUATION_START = "Evaluating retrieval for the {name} dataset..."
DATASET_COMPLETE = "Finished the {name} dataset pipeline."

CONTINUE_PROMPT = "Press Enter to continue"
QUESTION_DEFAULT = "How do I configure the OpenAI server?"
SEARCH_PATH_DEFAULT = "data/output/search_results/single_search.json"
ANSWER_PATH_DEFAULT = "data/output/search_results/single_answer.json"
DATASET_WORKFLOWS = (
    (
        "documentation",
        "data/datasets/UnansweredQuestions/dataset_docs_public.json",
        "data/datasets/AnsweredQuestions/dataset_docs_public.json",
    ),
    (
        "code",
        "data/datasets/UnansweredQuestions/dataset_code_public.json",
        "data/datasets/AnsweredQuestions/dataset_code_public.json",
    ),
)
DATASET_SEARCH_DIRECTORY = "data/output/search_results/UnansweredQuestions"
DATASET_ANSWER_DIRECTORY = (
    "data/output/search_results_and_answer/UnansweredQuestions"
)
