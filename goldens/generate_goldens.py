import os, sys, json, random
from pathlib import Path

# Free-tier providers rate-limit aggressively; let DeepEval retries wait out 429s.
# These MUST be set before importing deepeval: its retry decorators read the
# settings at import time.
os.environ.setdefault("DEEPEVAL_RETRY_MAX_ATTEMPTS", "8")
os.environ.setdefault("DEEPEVAL_RETRY_CAP_SECONDS", "35")
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "60")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "900")

from dotenv import load_dotenv
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import FiltrationConfig
from langchain_text_splitters.character import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# DeepEval prints emoji; Windows consoles/pipes default to cp1252 and crash.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

load_dotenv(BASE_DIR / ".env")

from src.free_model import FreeChatModel


# --- reuse your own VTT cleaning + chunking (same as the retriever) ---
def load_chunks():
    chunks = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    for path in sorted((BASE_DIR / "data").glob("*.vtt")):
        with open(path, encoding="utf-8") as f:
            lines = [ln.strip().lstrip("\ufeff") for ln in f
                     if ln.strip() and not ln.strip().startswith("WEBVTT") and "-->" not in ln]
        for chunk in splitter.split_text(" ".join(lines)):
            chunks.append((chunk, path.name))
    return chunks


# --- generate ---
random.seed(42)
chunks = load_chunks()
sample = random.sample(chunks, min(15, len(chunks)))     # ~12 chunks -> keep the set small
contexts = [[c] for c, _ in sample]                       # each context = one chunk
source_files = [src for _, src in sample]

# Free model (Cohere compatibility API by default; see src/free_model.py).
GOLDEN_MODEL = FreeChatModel()
synthesizer = Synthesizer(
    model=GOLDEN_MODEL,
    async_mode=False,
    # Skip the critic/rewrite loop: it multiplies API calls per context and
    # free-tier rate limits are tight.
    filtration_config=FiltrationConfig(
        synthetic_input_quality_threshold=0.0,
        max_quality_retries=0,
        critic_model=GOLDEN_MODEL,
    ),
)
goldens = synthesizer.generate_goldens_from_contexts(
    contexts=contexts,
    include_expected_output=True,       # <-- THIS gives you the ideal_answer
    max_goldens_per_context=1,          # 1 question per chunk -> ~12 goldens
    source_files=source_files,
)


# --- convert to YOUR schema (id / query / ideal_answer / source) ---
rows = []
for i, g in enumerate(goldens, 1):
    rows.append({
        "id": i,
        "query": g.input,
        "ideal_answer": g.expected_output,
        "source": g.source_file or "unknown",
    })

out_path = BASE_DIR / "goldens" / "retriever_deepeval_goldens.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2, ensure_ascii=False)

print(f"wrote {len(rows)} DRAFT goldens -> {out_path}")
print("!! REVIEW EVERY ONE before using: check grounding, trim padding, fix leading questions.")
