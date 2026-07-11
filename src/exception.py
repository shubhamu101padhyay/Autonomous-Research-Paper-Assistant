"""
src/exception.py
----------------
Custom exception hierarchy for the Autonomous Research Paper Assistant.

Design Goals
------------
- Every raised exception carries the *original* traceback context:
  source file, line number, and the exception message — making log triage
  fast without having to dig through raw tracebacks.
- A single ``format_exception_message()`` utility is shared between the
  exception class and any top-level ``except`` blocks that want structured
  error strings without re-raising.
- The ``ResearchPaperAssistantError`` base class is subclassed per pipeline
  stage so that callers can catch specific failure domains (ingestion vs.
  parsing vs. embedding) independently.

Usage
-----
>>> from src.exception import DataIngestionError
>>> raise DataIngestionError("arXiv API returned 503")

In a bare except block:
>>> except Exception as e:
...     raise DataIngestionError(str(e)) from e
"""

from __future__ import annotations

import sys
import traceback


# ---------------------------------------------------------------------------
# Shared utility
# ---------------------------------------------------------------------------

def format_exception_message(
    error: Exception | str,
    exc_tb: "traceback.TracebackType | None" = None,
) -> str:
    """Build a human-readable, single-line error summary.

    Parameters
    ----------
    error:
        The exception object (or a plain string message).
    exc_tb:
        The traceback object from ``sys.exc_info()[2]``. When supplied the
        message will include the file name and line number of the error site.

    Returns
    -------
    str
        Formatted string: ``"[script.py:42] ExceptionType: message"``
    """
    error_message = str(error)

    if exc_tb is not None:
        # Walk to the innermost (deepest) frame of the traceback
        tb = exc_tb
        while tb.tb_next is not None:
            tb = tb.tb_next

        script_name: str = tb.tb_frame.f_code.co_filename
        line_number: int = tb.tb_lineno
        error_type: str = type(error).__name__ if isinstance(error, Exception) else "Error"

        error_message = (
            f"[{script_name}:{line_number}] {error_type}: {error_message}"
        )

    return error_message


# ---------------------------------------------------------------------------
# Base exception
# ---------------------------------------------------------------------------

class ResearchPaperAssistantError(Exception):
    """Root exception for all project-specific errors.

    Captures the originating script name and line number automatically from
    the current ``sys.exc_info()`` traceback so that every ``raise`` site
    produces a self-documenting error message.

    Parameters
    ----------
    message:
        Human-readable description of what went wrong.
    """

    def __init__(self, message: str) -> None:
        _exc_info = sys.exc_info()
        exc_tb = _exc_info[2]  # may be None if raised outside an except block

        self.error_message: str = format_exception_message(
            message,  # type: ignore[arg-type]
            exc_tb=exc_tb,
        )
        super().__init__(self.error_message)

    def __str__(self) -> str:  # noqa: D105
        return self.error_message


# ---------------------------------------------------------------------------
# Stage-specific subclasses
# ---------------------------------------------------------------------------

class DataIngestionError(ResearchPaperAssistantError):
    """Raised when the arXiv API fetch or metadata persistence fails."""


class DataTransformationError(ResearchPaperAssistantError):
    """Raised during PDF parsing, text cleaning, or chunking failures."""


class EmbeddingError(ResearchPaperAssistantError):
    """Raised when embedding generation or caching fails."""


class VectorStoreError(ResearchPaperAssistantError):
    """Raised when ChromaDB read/write operations fail."""


class KnowledgeGraphError(ResearchPaperAssistantError):
    """Raised on Neo4j connection or graph mutation failures."""


class NERExtractionError(ResearchPaperAssistantError):
    """Raised when NER / relation extraction steps fail."""


class RAGChainError(ResearchPaperAssistantError):
    """Raised during LangChain / LlamaIndex RAG pipeline failures."""


class ConfigurationError(ResearchPaperAssistantError):
    """Raised when a required config key is missing or malformed."""

class GraphMLError(ResearchPaperAssistantError):
    """Raised when Node2Vec graph embedding or recommendation lookup fails."""


class TopicModelingError(ResearchPaperAssistantError):
    """Raised when BERTopic fitting or topic lookup fails."""
