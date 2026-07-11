"""
src/components/data_ingestion.py
---------------------------------
ETL — Extract Stage: Fetch research paper metadata from the live arXiv API.

What this module does
---------------------
1. Queries the arXiv Atom feed API for papers in ``cs.LG`` or ``cs.CL``.
2. Paginates through results in configurable batch sizes to stay within
   API rate-limit guidelines (3-second delay between requests).
3. Deduplicates entries by arXiv paper ID.
4. Serialises the collected metadata to ``data/metadata.json``.

arXiv API reference
-------------------
  Endpoint : http://export.arxiv.org/api/query
  Docs     : https://arxiv.org/help/api/user-manual

Limits & constraints (per project_context.md)
----------------------------------------------
- Categories  : cs.LG, cs.CL only
- Max results : 500 papers
- No Kaggle bulk download — only live API calls

Usage (standalone)
------------------
    python -m src.components.data_ingestion

Or import and call programmatically:
    from src.components.data_ingestion import DataIngestionPipeline
    pipeline = DataIngestionPipeline()
    papers = pipeline.run()
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.exception import DataIngestionError
from src.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants — override via environment variables or config.yaml later
# ---------------------------------------------------------------------------
ARXIV_API_URL: str = "http://export.arxiv.org/api/query"

# Target categories (space-separated OR query in the arXiv search syntax)
CATEGORIES: list[str] = ["cs.LG", "cs.CL"]

# Total papers to collect across all categories (hard cap)
MAX_RESULTS: int = 500

# arXiv recommends fetching ≤ 100 records per request to avoid timeouts
BATCH_SIZE: int = 100

# Polite delay between successive API requests (seconds)
REQUEST_DELAY_SECONDS: float = 3.0

# Output path (relative to project root)
OUTPUT_PATH: Path = Path(__file__).resolve().parents[2] / "data" / "metadata.json"

# Atom XML namespace
ATOM_NS: str = "http://www.w3.org/2005/Atom"
ARXIV_NS: str = "http://arxiv.org/schemas/atom"


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class PaperMetadata:
    """Structured representation of a single arXiv paper record."""

    id: str                      # e.g. "2101.00001v3"
    arxiv_id: str                # short ID stripped of version, e.g. "2101.00001"
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    primary_category: str
    published: str               # ISO-8601 date string
    updated: str
    pdf_url: str
    abs_url: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_query_url(category: str, start: int, max_results: int) -> str:
    """Construct a fully-encoded arXiv API request URL.

    Parameters
    ----------
    category:
        arXiv category string, e.g. ``"cs.LG"``.
    start:
        Zero-based result offset for pagination.
    max_results:
        Number of results to fetch in this batch.

    Returns
    -------
    str
        Fully-encoded URL string.
    """
    params = urllib.parse.urlencode(
        {
            "search_query": f"cat:{category}",
            "start": start,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    return f"{ARXIV_API_URL}?{params}"


def _safe_text(element: ET.Element | None) -> str:
    """Return stripped text content or empty string if element is None."""
    return (element.text or "").strip() if element is not None else ""


def _parse_feed(xml_bytes: bytes) -> list[PaperMetadata]:
    """Parse the Atom XML feed returned by arXiv and extract paper records.

    Parameters
    ----------
    xml_bytes:
        Raw XML response body.

    Returns
    -------
    list[PaperMetadata]
        Parsed paper records. Empty list if the feed contains no entries.

    Raises
    ------
    DataIngestionError
        If the XML cannot be parsed or a required field is missing.
    """
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise DataIngestionError(
            f"Failed to parse arXiv XML response: {exc}"
        ) from exc

    papers: list[PaperMetadata] = []

    for entry in root.findall(f"{{{ATOM_NS}}}entry"):
        try:
            raw_id: str = _safe_text(entry.find(f"{{{ATOM_NS}}}id"))
            # raw_id looks like: http://arxiv.org/abs/2101.00001v3
            short_id: str = raw_id.split("/abs/")[-1]          # "2101.00001v3"
            arxiv_id: str = short_id.rsplit("v", 1)[0]         # "2101.00001"

            title: str = " ".join(
                _safe_text(entry.find(f"{{{ATOM_NS}}}title")).split()
            )
            abstract: str = " ".join(
                _safe_text(entry.find(f"{{{ATOM_NS}}}summary")).split()
            )
            published: str = _safe_text(entry.find(f"{{{ATOM_NS}}}published"))
            updated: str = _safe_text(entry.find(f"{{{ATOM_NS}}}updated"))

            authors: list[str] = [
                _safe_text(a.find(f"{{{ATOM_NS}}}name"))
                for a in entry.findall(f"{{{ATOM_NS}}}author")
            ]

            # Category tags
            categories: list[str] = [
                tag.get("term", "")
                for tag in entry.findall(f"{{{ATOM_NS}}}category")
            ]
            primary_cat_el = entry.find(
                f"{{{ARXIV_NS}}}primary_category"
            )
            primary_category: str = (
                primary_cat_el.get("term", "") if primary_cat_el is not None else ""
            )

            # Links — find the PDF link
            pdf_url: str = ""
            abs_url: str = ""
            for link in entry.findall(f"{{{ATOM_NS}}}link"):
                rel = link.get("rel", "")
                title_attr = link.get("title", "")
                href = link.get("href", "")
                if title_attr == "pdf" or rel == "related":
                    pdf_url = href
                elif rel == "alternate":
                    abs_url = href

            # Fallback PDF url construction
            if not pdf_url and arxiv_id:
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
            if not abs_url and arxiv_id:
                abs_url = f"https://arxiv.org/abs/{arxiv_id}"

            papers.append(
                PaperMetadata(
                    id=short_id,
                    arxiv_id=arxiv_id,
                    title=title,
                    abstract=abstract,
                    authors=authors,
                    categories=categories,
                    primary_category=primary_category,
                    published=published,
                    updated=updated,
                    pdf_url=pdf_url,
                    abs_url=abs_url,
                )
            )
        except Exception as exc:
            # Log and skip malformed entries rather than aborting the whole run
            logger.warning("Skipping malformed entry due to: %s", exc)
            continue

    return papers


def _fetch_batch(url: str) -> bytes:
    """Perform an HTTP GET to the arXiv API and return raw response bytes.

    Parameters
    ----------
    url:
        Fully-encoded arXiv API URL.

    Returns
    -------
    bytes
        Raw response body.

    Raises
    ------
    DataIngestionError
        On any network-level error or non-200 HTTP response.
    """
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ResearchPaperAssistant/1.0 (academic project)"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            status = resp.getcode()
            if status != 200:
                raise DataIngestionError(
                    f"arXiv API returned HTTP {status} for URL: {url}"
                )
            return resp.read()
    except DataIngestionError:
        raise
    except Exception as exc:
        raise DataIngestionError(
            f"Network error while fetching '{url}': {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Main pipeline class
# ---------------------------------------------------------------------------

class DataIngestionPipeline:
    """Orchestrate the full arXiv metadata fetch for Phase 1.

    Parameters
    ----------
    categories:
        arXiv category codes to query. Defaults to ``["cs.LG", "cs.CL"]``.
    max_results:
        Maximum number of unique papers to collect in total.
    batch_size:
        Number of records to request per API call.
    output_path:
        Destination file for the serialised JSON metadata.
    request_delay:
        Seconds to sleep between successive API requests.
    """

    def __init__(
        self,
        categories: list[str] | None = None,
        max_results: int = MAX_RESULTS,
        batch_size: int = BATCH_SIZE,
        output_path: Path = OUTPUT_PATH,
        request_delay: float = REQUEST_DELAY_SECONDS,
    ) -> None:
        self.categories = categories or CATEGORIES
        self.max_results = max_results
        self.batch_size = batch_size
        self.output_path = output_path
        self.request_delay = request_delay

        # Budget per category: split max_results evenly
        self._per_category_limit: int = max_results // len(self.categories)
        logger.info(
            "DataIngestionPipeline initialised | categories=%s | "
            "max_results=%d | batch_size=%d | per_category_limit=%d",
            self.categories,
            self.max_results,
            self.batch_size,
            self._per_category_limit,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fetch_category(self, category: str) -> list[PaperMetadata]:
        """Paginate through the arXiv API for a single category.

        Parameters
        ----------
        category:
            arXiv category code, e.g. ``"cs.LG"``.

        Returns
        -------
        list[PaperMetadata]
            All papers fetched for this category (up to ``_per_category_limit``).
        """
        collected: list[PaperMetadata] = []
        start: int = 0
        seen_ids: set[str] = set()

        logger.info("Starting fetch for category '%s'", category)

        while len(collected) < self._per_category_limit:
            remaining = self._per_category_limit - len(collected)
            batch_n = min(self.batch_size, remaining)
            url = _build_query_url(category, start=start, max_results=batch_n)

            logger.debug(
                "  Fetching batch | category=%s | start=%d | max_results=%d",
                category, start, batch_n,
            )

            try:
                raw_xml = _fetch_batch(url)
            except DataIngestionError as exc:
                logger.error(
                    "Batch fetch failed for category '%s' at offset %d: %s",
                    category, start, exc,
                )
                break  # Move to next category rather than crash the run

            batch = _parse_feed(raw_xml)

            if not batch:
                logger.info(
                    "No more results for category '%s' at offset %d. Stopping.",
                    category, start,
                )
                break

            # Deduplicate within this category
            new_papers = [p for p in batch if p.arxiv_id not in seen_ids]
            for p in new_papers:
                seen_ids.add(p.arxiv_id)
                collected.append(p)

            logger.info(
                "  category='%s' | batch=%d | new=%d | total_so_far=%d",
                category, len(batch), len(new_papers), len(collected),
            )

            start += len(batch)

            if start >= self._per_category_limit + batch_n:
                # Reached API pagination ceiling
                break

            if len(collected) < self._per_category_limit:
                logger.debug(
                    "Sleeping %.1fs before next request …", self.request_delay
                )
                time.sleep(self.request_delay)

        logger.info(
            "Finished category '%s' — collected %d papers.",
            category, len(collected),
        )
        return collected

    def _save_metadata(self, papers: list[PaperMetadata]) -> None:
        """Serialise the collected papers to JSON.

        Parameters
        ----------
        papers:
            List of paper metadata objects to persist.

        Raises
        ------
        DataIngestionError
            If the file cannot be written.
        """
        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            payload = [asdict(p) for p in papers]
            with self.output_path.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
            logger.info(
                "Metadata saved | path=%s | records=%d",
                self.output_path, len(payload),
            )
        except Exception as exc:
            raise DataIngestionError(
                f"Failed to write metadata to '{self.output_path}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> list[PaperMetadata]:
        """Execute the full ingestion pipeline.

        Fetches papers for every configured category, deduplicates across
        categories, caps at ``max_results``, and persists the result to
        ``output_path``.

        Returns
        -------
        list[PaperMetadata]
            Deduplicated list of fetched paper records.

        Raises
        ------
        DataIngestionError
            Propagated from network or file I/O failures.
        """
        logger.info("=" * 60)
        logger.info("Data Ingestion Pipeline — START")
        logger.info("=" * 60)

        all_papers: list[PaperMetadata] = []
        global_seen: set[str] = set()

        try:
            for category in self.categories:
                cat_papers = self._fetch_category(category)

                # Cross-category dedup
                unique = [p for p in cat_papers if p.arxiv_id not in global_seen]
                for p in unique:
                    global_seen.add(p.arxiv_id)
                    all_papers.append(p)

                logger.info(
                    "Cross-category dedup | category=%s | unique_added=%d | "
                    "running_total=%d",
                    category, len(unique), len(all_papers),
                )

                if len(all_papers) >= self.max_results:
                    logger.info(
                        "Reached global max_results cap (%d). Stopping.",
                        self.max_results,
                    )
                    break

            # Enforce hard cap
            all_papers = all_papers[: self.max_results]

            self._save_metadata(all_papers)

        except DataIngestionError:
            raise
        except Exception as exc:
            raise DataIngestionError(
                f"Unexpected failure in DataIngestionPipeline.run(): {exc}"
            ) from exc

        logger.info("=" * 60)
        logger.info(
            "Data Ingestion Pipeline — DONE | total_papers=%d", len(all_papers)
        )
        logger.info("=" * 60)

        return all_papers


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pipeline = DataIngestionPipeline()
    papers = pipeline.run()
    print(f"\n[OK] Ingestion complete. {len(papers)} papers saved to {OUTPUT_PATH}")
