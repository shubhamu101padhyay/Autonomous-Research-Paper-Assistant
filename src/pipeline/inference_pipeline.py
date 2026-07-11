"""
src/pipeline/inference_pipeline.py
------------------------------------
Phase 2 — Inference Pipeline: Terminal interface for the RAG system.

This script wires together the full query → retrieve → generate → cite
flow and prints a structured response to stdout.

It can be run in two modes:

  1. Single hardcoded query (default, no args):
       python -m src.pipeline.inference_pipeline

  2. Interactive multi-query session (--interactive):
       python -m src.pipeline.inference_pipeline --interactive

  3. Custom one-off query (--query):
       python -m src.pipeline.inference_pipeline --query "What is LoRA?"

LLM auto-selection (in priority order):
  OPENAI_API_KEY     → ChatOpenAI   (gpt-4o-mini)
  ANTHROPIC_API_KEY  → ChatAnthropic (claude-3-haiku)
  GOOGLE_API_KEY     → ChatGoogleGenerativeAI (gemini-1.5-flash)
  (none set)         → Local flan-t5-base (CPU, no key needed)

Override model within a provider:
  OPENAI_MODEL=gpt-4o  python -m src.pipeline.inference_pipeline
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make src/ importable when run as __main__ directly
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.exception import RAGChainError
from src.logger import get_logger
from src.components.rag_chain import RAGChain, RAGResponse

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Default test queries (used when no --query flag is passed)
# ---------------------------------------------------------------------------
DEFAULT_QUERIES: list[str] = [
    "What is the role of self-attention in transformers?",
    "How do diffusion models generate images?",
    "What techniques are used for reducing LLM memory usage?",
]

TOP_K: int = 5   # chunks to retrieve per query


# ---------------------------------------------------------------------------
# Pretty print helpers (ASCII-safe for Windows terminals)
# ---------------------------------------------------------------------------

def _safe_print(text: str) -> None:
    """Print text, replacing un-encodable chars for Windows cp1252 terminals."""
    safe = text.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(
        sys.stdout.encoding or "utf-8"
    )
    print(safe)


def _print_response(response: RAGResponse) -> None:
    """Print the formatted RAG response to stdout."""
    _safe_print(response.format())


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------

def run_query(chain: RAGChain, question: str) -> RAGResponse:
    """Execute a single RAG query and return the structured response.

    Parameters
    ----------
    chain:
        Initialised RAGChain instance (reused across queries for efficiency).
    question:
        Natural-language question string.

    Returns
    -------
    RAGResponse
        Structured response with answer + citations.
    """
    logger.info("Running inference for: '%s'", question[:80])
    t0 = time.time()

    try:
        response = chain.query(question)
    except RAGChainError as exc:
        logger.error("RAGChainError: %s", exc)
        raise

    elapsed = time.time() - t0
    logger.info(
        "Inference complete | %.2fs | citations=%d | chunks=%d",
        elapsed, len(response.citations), response.num_chunks_retrieved,
    )
    return response


# ---------------------------------------------------------------------------
# Run modes
# ---------------------------------------------------------------------------

def run_single(chain: RAGChain, query: str) -> None:
    """Run one query and print the result."""
    _safe_print(f"\n[*] Query: {query}\n")
    response = run_query(chain, query)
    _safe_print("\n")
    _print_response(response)


def run_default_test(chain: RAGChain) -> None:
    """Run the default hardcoded test query (first in DEFAULT_QUERIES list)."""
    _safe_print("\n" + "=" * 70)
    _safe_print("  Autonomous Research Paper Assistant — RAG Inference Test")
    _safe_print("=" * 70)
    _safe_print(
        f"\nRunning hardcoded test query (1 of {len(DEFAULT_QUERIES)} defaults):\n"
    )

    query = DEFAULT_QUERIES[0]
    run_single(chain, query)

    _safe_print("\n[INFO] Additional test queries you can run with --query:")
    for i, q in enumerate(DEFAULT_QUERIES[1:], 2):
        _safe_print(f"  [{i}] {q}")
    _safe_print("")


def run_interactive(chain: RAGChain) -> None:
    """Start an interactive REPL for multi-turn querying."""
    _safe_print("\n" + "=" * 70)
    _safe_print("  Research Paper Assistant — Interactive Mode")
    _safe_print("  Type 'quit' or 'exit' to stop.")
    _safe_print("=" * 70 + "\n")

    while True:
        try:
            question = input("Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            _safe_print("\n[*] Exiting interactive mode.")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            _safe_print("[*] Goodbye.")
            break

        try:
            run_single(chain, question)
        except RAGChainError as exc:
            _safe_print(f"\n[ERROR] {exc}\n")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Research Paper Assistant — RAG Inference Pipeline"
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        default=None,
        help="Custom query string. Runs a single query and exits.",
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Start an interactive multi-query session.",
    )
    parser.add_argument(
        "--top-k", "-k",
        type=int,
        default=TOP_K,
        help=f"Number of chunks to retrieve per query (default: {TOP_K}).",
    )
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Inference Pipeline — START")
    logger.info("=" * 60)

    # Initialise the chain once (model load is expensive — reuse across queries)
    try:
        chain = RAGChain(top_k=args.top_k)
    except (RAGChainError, Exception) as exc:
        logger.error("Failed to initialise RAGChain: %s", exc)
        _safe_print(f"\n[ERROR] Could not initialise RAGChain:\n  {exc}\n")
        sys.exit(1)

    # Dispatch to the appropriate run mode
    try:
        if args.interactive:
            run_interactive(chain)
        elif args.query:
            run_single(chain, args.query)
        else:
            run_default_test(chain)
    except Exception as exc:
        logger.error("Unexpected error in inference pipeline: %s", exc)
        _safe_print(f"\n[ERROR] {exc}\n")
        sys.exit(1)

    logger.info("Inference Pipeline — DONE")


if __name__ == "__main__":
    main()
