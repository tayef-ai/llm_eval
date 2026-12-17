# eval_rag_pipeline.py
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# DeepEval prints emoji; Windows consoles/pipes default to cp1252 and crash.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Free-tier judge endpoints rate-limit aggressively; allow DeepEval to wait out 429s.
# These MUST be set before importing deepeval (it reads them at import time).
os.environ.setdefault("DEEPEVAL_RETRY_MAX_ATTEMPTS", "8")
os.environ.setdefault("DEEPEVAL_RETRY_CAP_SECONDS", "35")
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "120")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "3600")

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)

from src.rag_pipeline import RagPipeline
from src.free_model import FreeChatModel
from evals.harness import load_goldens, summarize_by_metric, print_summary

load_dotenv(BASE_DIR / ".env")

GOLDEN_PATH = BASE_DIR / "goldens" / "faithfulness_dataset.json"
JUDGE_MODEL = FreeChatModel()
JUDGE_MODEL_NAME = JUDGE_MODEL.name
THRESHOLD = 0.7


def run(rag):
    # 1. LOAD queries (we only need the queries --- context comes from the pipeline now)
    goldens = load_goldens(GOLDEN_PATH)

    # 2. RUN THE INJECTED PIPELINE per query, build a test case from LIVE output
    test_cases = []
    for g in goldens:
        result = rag.invoke(g["query"])          # retrieve -> rerank -> generate

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=result["answer"],       # what the generator produced
                retrieval_context=result["context"],  # what the RETRIEVER returned
            )
        )

    # 3. THE THREE TRIAD METRICS
    metrics = [
        ContextualRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

    # 4. EVALUATE --- truly sequential (rate-limit friendly), no cache, tagged with the config.
    # run_async=False avoids DeepEval's single gather timeout that covers ALL queued cases
    # when max_concurrent=1; otherwise 15 slow cases exceed it and raise bare TimeoutError.
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        hyperparameters={
            "judge_model": JUDGE_MODEL_NAME,
            "threshold": THRESHOLD,
            "golden_set": str(GOLDEN_PATH),
        },
        cache_config=CacheConfig(write_cache=False, use_cache=False),
        async_config=AsyncConfig(run_async=False),
    )
    return summarize_by_metric(result)


def run_local():
    """Standalone convenience: build the pipeline, then run."""
    return run(RagPipeline())


if __name__ == "__main__":
    print_summary("rag_pipeline", run_local())
