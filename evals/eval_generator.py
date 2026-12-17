"""
evals/eval_generator.py
=======================
Component-level evaluation of the GENERATOR, in isolation.

Faithfulness: of the claims in the generated answer, how many are supported
by the context it was given? (Did the generator make things up?)

ISOLATION: we feed the generator the GOLDEN context (the known-good chunks
from the faithfulness dataset), NOT the retriever's output. So a low score
is purely the generator's fault --- the context was already correct.

    python -m evals.eval_generator
"""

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

# Free-tier judge endpoints rate-limit aggressively and can be slow on long
# judge prompts. Give each attempt more room, retry 429s/5xxs/timeouts, and
# keep the outer per-test-case budget generous.
os.environ.setdefault("DEEPEVAL_RETRY_MAX_ATTEMPTS", "8")
os.environ.setdefault("DEEPEVAL_RETRY_CAP_SECONDS", "35")
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "120")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "900")

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric

from src.generator import generate   # your generator: generate(query, context) -> answer
from src.free_model import FreeChatModel
from evals.harness import load_goldens, summarize_by_metric, print_summary

load_dotenv(BASE_DIR / ".env")

GOLDEN_PATH = BASE_DIR / "goldens" / "faithfulness_dataset.json"
JUDGE_MODEL = FreeChatModel()
JUDGE_MODEL_NAME = JUDGE_MODEL.name
THRESHOLD = 0.7


def run():
    # 1. LOAD the faithfulness golden set (query + ideal_context)
    goldens = load_goldens(GOLDEN_PATH)

    # 2. RUN THE GENERATOR on the GOLDEN context (isolation), build one test case each
    test_cases = []
    for g in goldens:
        context = g["ideal_context"]              # known-good context (list of chunk strings)
        answer = generate(g["query"], context)    # RUN the generator -> actual_output

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=answer,             # the generated answer we're judging
                retrieval_context=context,        # faithfulness checks the answer against THIS
                # no expected_output --- faithfulness never reads it
            )
        )

    # 3. THE METRICS --- decompose actual_output into claims, attribute each to context
    metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,   # prints WHY each score --- shows which claims were unsupported
        ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
        ),
    ]

    # 4. EVALUATE --- runs the metrics on every case, prints a report.
    #    Sequential (max_concurrent=1) so the free-tier judge is paced instead
    #    of getting a burst of 20 concurrent requests; no cache so a run always
    #    reflects the current generator/metrics.
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        hyperparameters={
            "judge_model": JUDGE_MODEL_NAME,
            "threshold": THRESHOLD,
            "golden_set": str(GOLDEN_PATH),
        },
        cache_config=CacheConfig(write_cache=False, use_cache=False),
        async_config=AsyncConfig(max_concurrent=1),
    )
    return summarize_by_metric(result)


if __name__ == "__main__":
    print_summary("generator", run())