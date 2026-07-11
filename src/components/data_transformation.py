"""
src/components/data_transformation.py
--------------------------------------
ETL — Transform Stage: Download PDFs, extract text, clean, and chunk.

Pipeline flow
-------------
  data/metadata.json
       │
       ▼
  Download PDF  ──►  artifacts/raw_papers/<arxiv_id>.pdf
       │
       ▼
  PyMuPDF extract text
       │
       ▼
  Text cleaning  (whitespace, ligatures, control chars, header/footer noise)
       │
       ▼
  RecursiveCharacterTextSplitter  (chunk_size=1000, chunk_overlap=200)
       │
       ▼
  artifacts/processed_chunks/chunked_data.json   (append mode, resumable)

Key design decisions
---------------------
- **Resumable**: already-processed arxiv_ids are skipped on re-run so a
  partial failure doesn't force a full restart.
- **PDF-first, skip on error**: if a PDF download or parse fails the paper
  is logged and skipped; the rest of the batch continues.
- **Single output file**: ``chunked_data.json`` is a JSON array where every
  element is one chunk with its originating paper metadata embedded — this
  makes the downstream embedding step a simple sequential read.
- **No external HTTP library**: uses ``urllib`` (stdlib) for downloads, same
  as data_ingestion.py.

Usage (standalone quick-test)
------------------------------
    # Process first 10 papers only
    python -m src.components.data_transformation --limit 10

    # Process everything
    python -m src.components.data_transformation
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import time
import unicodedata
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.exception import DataTransformationError
from src.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
METADATA_PATH: Path = PROJECT_ROOT / "data" / "metadata.json"
RAW_PDF_DIR: Path = PROJECT_ROOT / "artifacts" / "raw_papers"
CHUNKS_DIR: Path = PROJECT_ROOT / "artifacts" / "processed_chunks"
CHUNKS_JSON: Path = CHUNKS_DIR / "chunked_data.json"
CHUNKS_PKL: Path = CHUNKS_DIR / "chunked_data.pkl"

# ---------------------------------------------------------------------------
# Chunking config
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 200

# Polite delay between PDF downloads (seconds)
DOWNLOAD_DELAY: float = 2.0

# Minimum character length for a chunk to be kept (filter near-empty chunks)
MIN_CHUNK_LENGTH: int = 100

# PDF download request timeout (seconds)
DOWNLOAD_TIMEOUT: int = 60


# ---------------------------------------------------------------------------
# Data model for a single chunk record
# ---------------------------------------------------------------------------

@dataclass
class ChunkRecord:
    """One text chunk with its originating paper metadata embedded."""

    chunk_id: str          # "{arxiv_id}_chunk_{n:04d}"
    arxiv_id: str
    title: str
    authors: list[str]
    categories: list[str]
    primary_category: str
    published: str
    abs_url: str
    pdf_url: str
    chunk_index: int       # 0-based index within this paper
    total_chunks: int      # total chunks produced from this paper
    text: str              # the actual chunk content


# ---------------------------------------------------------------------------
# PDF download
# ---------------------------------------------------------------------------

def _download_pdf(pdf_url: str, dest_path: Path) -> Path:
    """Download a PDF from arXiv to ``dest_path``.

    Skips the download if the file already exists (resumable).

    Parameters
    ----------
    pdf_url:
        Direct PDF link, e.g. ``https://arxiv.org/pdf/2101.00001v1``.
    dest_path:
        Local file path to write the PDF to.

    Returns
    -------
    Path
        The ``dest_path`` after successful download or cache hit.

    Raises
    ------
    DataTransformationError
        On any network or HTTP error.
    """
    if dest_path.exists() and dest_path.stat().st_size > 0:
        logger.debug("PDF already cached: %s", dest_path.name)
        return dest_path

    logger.debug("Downloading PDF: %s", pdf_url)
    try:
        req = urllib.request.Request(
            pdf_url,
            headers={
                "User-Agent": "ResearchPaperAssistant/1.0 (academic project)",
                "Accept": "application/pdf",
            },
        )
        with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT) as resp:
            if resp.getcode() != 200:
                raise DataTransformationError(
                    f"HTTP {resp.getcode()} fetching PDF: {pdf_url}"
                )
            dest_path.write_bytes(resp.read())
    except DataTransformationError:
        raise
    except Exception as exc:
        raise DataTransformationError(
            f"Network error downloading '{pdf_url}': {exc}"
        ) from exc

    logger.debug("Saved PDF: %s (%.1f KB)", dest_path.name, dest_path.stat().st_size / 1024)
    return dest_path


# ---------------------------------------------------------------------------
# Text extraction (PyMuPDF)
# ---------------------------------------------------------------------------

def _extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract raw text from a PDF using PyMuPDF.

    Reads every page and concatenates page texts with a newline separator.

    Parameters
    ----------
    pdf_path:
        Path to a local PDF file.

    Returns
    -------
    str
        Raw concatenated text from all pages.

    Raises
    ------
    DataTransformationError
        If PyMuPDF cannot open or read the file.
    """
    try:
        import fitz  # PyMuPDF — imported here so the module loads even if fitz absent

        doc = fitz.open(str(pdf_path))
        pages_text: list[str] = []

        for page_num, page in enumerate(doc):
            try:
                pages_text.append(page.get_text("text"))
            except Exception as exc:
                logger.warning(
                    "Could not extract page %d from %s: %s",
                    page_num, pdf_path.name, exc,
                )

        doc.close()
        return "\n".join(pages_text)

    except DataTransformationError:
        raise
    except Exception as exc:
        raise DataTransformationError(
            f"PyMuPDF failed on '{pdf_path}': {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

# Pre-compiled patterns for efficiency
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"-\n(\w)")           # "hyphen-\nnewline" word joins
_LINE_BREAK = re.compile(r"(?<!\n)\n(?!\n)")     # single newlines → space
_MULTI_BLANK = re.compile(r"\n{3,}")             # 3+ blank lines → 2
_MULTI_SPACE = re.compile(r" {2,}")              # 2+ spaces → 1


def _clean_text(raw_text: str) -> str:
    """Apply a sequence of cleaning passes to raw PDF-extracted text.

    Cleaning steps (in order)
    -------------------------
    1. Unicode NFKC normalisation — resolves ligatures (ﬁ→fi), fancy quotes, etc.
    2. Strip control characters (non-printable ASCII).
    3. Rejoin soft-hyphen word breaks across line endings (``al-\\ngorithm`` → ``algorithm``).
    4. Collapse single newlines to spaces (preserves paragraph breaks).
    5. Collapse 3+ consecutive blank lines to 2.
    6. Collapse multiple spaces to one.
    7. Strip leading/trailing whitespace from the whole document.

    Parameters
    ----------
    raw_text:
        Text as returned by PyMuPDF's ``page.get_text()``.

    Returns
    -------
    str
        Cleaned text ready for chunking.
    """
    if not raw_text:
        return ""

    # Step 1: Unicode normalisation (resolves ﬁ, ﬂ, — etc.)
    text = unicodedata.normalize("NFKC", raw_text)

    # Step 2: Remove control chars (keep \t \n)
    text = _CONTROL_CHARS.sub("", text)

    # Step 3: Rejoin hyphenated line breaks
    text = _HYPHEN_BREAK.sub(r"\1", text)

    # Step 4: Single newlines → space
    text = _LINE_BREAK.sub(" ", text)

    # Step 5: Collapse excessive blank lines
    text = _MULTI_BLANK.sub("\n\n", text)

    # Step 6: Collapse multiple spaces
    text = _MULTI_SPACE.sub(" ", text)

    # Step 7: Strip overall
    return text.strip()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _chunk_text(text: str) -> list[str]:
    """Split cleaned text into overlapping chunks via LangChain.

    Uses ``RecursiveCharacterTextSplitter`` which tries to split on
    paragraph breaks first, then sentence boundaries, then words, then
    characters — preserving semantic coherence as much as possible.

    Parameters
    ----------
    text:
        Cleaned document text.

    Returns
    -------
    list[str]
        List of non-empty chunk strings, each at least ``MIN_CHUNK_LENGTH``
        characters long.

    Raises
    ------
    DataTransformationError
        If LangChain is unavailable or the splitter fails.
    """
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter
        except ImportError as exc:
            raise DataTransformationError(
                "LangChain text splitters not installed. "
                "Run: pip install langchain langchain-text-splitters"
            ) from exc

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    try:
        raw_chunks = splitter.split_text(text)
    except Exception as exc:
        raise DataTransformationError(f"RecursiveCharacterTextSplitter failed: {exc}") from exc

    # Filter out near-empty chunks (headers, page numbers, etc.)
    return [c.strip() for c in raw_chunks if len(c.strip()) >= MIN_CHUNK_LENGTH]


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def _load_existing_chunks() -> tuple[list[dict[str, Any]], set[str]]:
    """Load previously-saved chunks from disk (resumability).

    Returns
    -------
    tuple[list, set]
        - Existing chunk records as plain dicts.
        - Set of ``arxiv_id`` values already processed.
    """
    if not CHUNKS_JSON.exists():
        return [], set()

    try:
        existing: list[dict] = json.loads(CHUNKS_JSON.read_text(encoding="utf-8"))
        done_ids: set[str] = {rec["arxiv_id"] for rec in existing}
        logger.info(
            "Resuming: loaded %d existing chunks covering %d papers.",
            len(existing), len(done_ids),
        )
        return existing, done_ids
    except Exception as exc:
        logger.warning("Could not read existing chunks file (%s) — starting fresh.", exc)
        return [], set()


def _save_chunks(records: list[dict[str, Any]]) -> None:
    """Atomically persist chunk records to JSON and Pickle.

    Parameters
    ----------
    records:
        Full list of all chunk dicts (existing + newly added).
    """
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        CHUNKS_JSON.write_text(
            json.dumps(records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Saved %d chunks to %s", len(records), CHUNKS_JSON)
    except Exception as exc:
        raise DataTransformationError(
            f"Failed to write {CHUNKS_JSON}: {exc}"
        ) from exc

    try:
        with CHUNKS_PKL.open("wb") as fh:
            pickle.dump(records, fh, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved pickle: %s", CHUNKS_PKL)
    except Exception as exc:
        logger.warning("Could not save pickle file: %s", exc)


# ---------------------------------------------------------------------------
# Main pipeline class
# ---------------------------------------------------------------------------

class DataTransformationPipeline:
    """Orchestrate PDF download, text extraction, cleaning, and chunking.

    Parameters
    ----------
    metadata_path:
        Path to the ``metadata.json`` produced by ``DataIngestionPipeline``.
    limit:
        If set, process only the first N papers (useful for test runs).
    skip_download:
        If True, skip papers whose PDF is not already cached. Useful for
        offline runs. Defaults to False.
    """

    def __init__(
        self,
        metadata_path: Path = METADATA_PATH,
        limit: int | None = None,
        skip_download: bool = False,
    ) -> None:
        self.metadata_path = metadata_path
        self.limit = limit
        self.skip_download = skip_download

        RAW_PDF_DIR.mkdir(parents=True, exist_ok=True)
        CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

        logger.info(
            "DataTransformationPipeline init | limit=%s | skip_download=%s",
            limit, skip_download,
        )

    # ------------------------------------------------------------------
    def _load_metadata(self) -> list[dict[str, Any]]:
        """Read and optionally slice the metadata records."""
        try:
            records: list[dict] = json.loads(
                self.metadata_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise DataTransformationError(
                f"Cannot read metadata from '{self.metadata_path}': {exc}"
            ) from exc

        logger.info("Loaded %d paper records from metadata.", len(records))

        if self.limit is not None:
            records = records[: self.limit]
            logger.info("Limiting to first %d papers for this run.", self.limit)

        return records

    # ------------------------------------------------------------------
    def _process_paper(
        self,
        paper: dict[str, Any],
        index: int,
        total: int,
    ) -> list[ChunkRecord]:
        """Download, extract, clean, and chunk a single paper.

        Returns an empty list if any step fails (error is logged, not raised).
        """
        arxiv_id: str = paper["arxiv_id"]
        pdf_url: str = paper.get("pdf_url", "")
        title: str = paper.get("title", "")

        logger.info("[%d/%d] Processing: %s | %s", index + 1, total, arxiv_id, title[:60])

        # ---- Download ----
        pdf_path = RAW_PDF_DIR / f"{arxiv_id.replace('/', '_')}.pdf"

        if not pdf_url:
            logger.warning("  No pdf_url for %s — skipping.", arxiv_id)
            return []

        if self.skip_download and not pdf_path.exists():
            logger.warning("  PDF not cached and skip_download=True — skipping %s.", arxiv_id)
            return []

        try:
            _download_pdf(pdf_url, pdf_path)
        except DataTransformationError as exc:
            logger.error("  Download failed for %s: %s", arxiv_id, exc)
            return []

        # ---- Extract ----
        try:
            raw_text = _extract_text_from_pdf(pdf_path)
        except DataTransformationError as exc:
            logger.error("  PDF extraction failed for %s: %s", arxiv_id, exc)
            return []

        if not raw_text.strip():
            logger.warning("  Empty text extracted from %s — skipping.", arxiv_id)
            return []

        logger.debug("  Raw text length: %d chars", len(raw_text))

        # ---- Clean ----
        cleaned = _clean_text(raw_text)
        logger.debug("  Cleaned text length: %d chars", len(cleaned))

        # ---- Chunk ----
        try:
            chunks = _chunk_text(cleaned)
        except DataTransformationError as exc:
            logger.error("  Chunking failed for %s: %s", arxiv_id, exc)
            return []

        if not chunks:
            logger.warning("  No valid chunks produced for %s — skipping.", arxiv_id)
            return []

        logger.info(
            "  Produced %d chunks (avg %.0f chars each)",
            len(chunks),
            sum(len(c) for c in chunks) / len(chunks),
        )

        # ---- Build records ----
        chunk_records: list[ChunkRecord] = []
        for i, chunk_text in enumerate(chunks):
            chunk_records.append(
                ChunkRecord(
                    chunk_id=f"{arxiv_id}_chunk_{i:04d}",
                    arxiv_id=arxiv_id,
                    title=title,
                    authors=paper.get("authors", []),
                    categories=paper.get("categories", []),
                    primary_category=paper.get("primary_category", ""),
                    published=paper.get("published", ""),
                    abs_url=paper.get("abs_url", ""),
                    pdf_url=pdf_url,
                    chunk_index=i,
                    total_chunks=len(chunks),
                    text=chunk_text,
                )
            )

        return chunk_records

    # ------------------------------------------------------------------
    def run(self) -> list[dict[str, Any]]:
        """Execute the full transformation pipeline.

        Returns
        -------
        list[dict]
            All chunk records (existing + newly produced) as plain dicts.
        """
        logger.info("=" * 60)
        logger.info("Data Transformation Pipeline — START")
        logger.info("=" * 60)

        papers = self._load_metadata()

        # Resumability: skip already-processed papers
        all_chunks, done_ids = _load_existing_chunks()
        papers_to_process = [p for p in papers if p["arxiv_id"] not in done_ids]

        logger.info(
            "Papers to process: %d (skipping %d already done)",
            len(papers_to_process), len(done_ids),
        )

        success_count = 0
        fail_count = 0

        try:
            for idx, paper in enumerate(papers_to_process):
                chunk_records = self._process_paper(paper, idx, len(papers_to_process))

                if chunk_records:
                    all_chunks.extend(asdict(cr) for cr in chunk_records)
                    success_count += 1
                else:
                    fail_count += 1

                # Save after every paper so progress is not lost on crash
                _save_chunks(all_chunks)

                # Polite delay between downloads
                if idx < len(papers_to_process) - 1:
                    time.sleep(DOWNLOAD_DELAY)

        except KeyboardInterrupt:
            logger.warning("Interrupted by user — partial results saved.")
        except Exception as exc:
            raise DataTransformationError(
                f"Unexpected error in DataTransformationPipeline.run(): {exc}"
            ) from exc

        logger.info("=" * 60)
        logger.info(
            "Data Transformation Pipeline — DONE | "
            "success=%d | failed=%d | total_chunks=%d",
            success_count, fail_count, len(all_chunks),
        )
        logger.info("Output: %s", CHUNKS_JSON)
        logger.info("=" * 60)

        return all_chunks


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ETL Transform: download PDFs, parse, clean, and chunk."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N papers (omit for all).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip papers whose PDF is not already in artifacts/raw_papers/.",
    )
    args = parser.parse_args()

    pipeline = DataTransformationPipeline(
        limit=args.limit,
        skip_download=args.skip_download,
    )
    result = pipeline.run()
    print(f"\n[OK] Transformation complete. {len(result)} total chunks saved to {CHUNKS_JSON}")
