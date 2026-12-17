# eval_retriever.py
import os
import sys
from pathlib import Path

# Put the project root on sys.path so `src.*` and `evals.*` resolve whether this
# file is run as `python evals/eval_retriever.py` or `python -m evals.eval_retriever`.
BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# DeepEval prints emoji; Windows consoles/pipes default to cp1252 and crash.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Groq's free tier rate-limits aggressively; let retries wait out 429s.
# Setting retries alone shrinks DeepEval's derived per-attempt timeout, so
# raise the timeout overrides explicitly.
os.environ.setdefault("DEEPEVAL_RETRY_MAX_ATTEMPTS", "8")
os.environ.setdefault("DEEPEVAL_RETRY_CAP_SECONDS", "35")
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "60")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "900")

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from src.reranker import RerankingRetriever
from src.retriever import build_retriever
from evals.harness import load_goldens, summarize_by_metric, print_summary
from src.free_model import FreeChatModel

load_dotenv(BASE_DIR / ".env")
GOLDEN_PATH = BASE_DIR/"goldens/retriever_goldens.json"
JUDGE_MODEL = FreeChatModel()
JUDGE_MODEL_NAME = JUDGE_MODEL.name
THRESHOLD = 0.7


def run(retriever):
    # 1. LOAD the golden set --- the fixed, human-authored truth
    goldens = load_goldens(GOLDEN_PATH)

    # 2. RUN THE INJECTED RETRIEVER on each question to fill retrieval_context,
    #    then build one test case per golden.
    test_cases = []
    for g in goldens:
        retrieved = retriever.invoke(g["query"])
        retrieval_context = [doc.page_content for doc in retrieved]

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                expected_output=g["ideal_answer"],
                retrieval_context=retrieval_context,
                actual_output="(generator not evaluated in this run)",
            )
        )

    # 3. THE METRICS --- recall (did we miss?) and precision (ranked well?)
    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

    # 4. EVALUATE --- every metric on every case, sequential (rate-limit friendly), printed report.
    #    hyperparameters travel with the run so the report is tagged with the config.
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        hyperparameters={
            "retriever": "reranker",          # vs "reranked" when you swap it in
            "embedding_model": "all-MiniLM-L6-v2",
            "chunk_size": 1000,
            "chunk_overlap": 150,
            "top_k": 5,
            "judge_model": JUDGE_MODEL_NAME,
            "golden_set": str(GOLDEN_PATH),
        },
        cache_config=CacheConfig(write_cache=False, use_cache=False),
        async_config=AsyncConfig(max_concurrent=1),
    )
    return summarize_by_metric(result)


def run_local():
    """Standalone convenience: build the retriever, then run."""
    return run(RerankingRetriever())


if __name__ == "__main__":
    print_summary("retriever", run_local())