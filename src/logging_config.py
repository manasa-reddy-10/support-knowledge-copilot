"""Logging setup shared by local scripts and the Streamlit application."""
from __future__ import annotations
import logging

def configure_logging(level: int = logging.INFO) -> None:
    """Configure readable console logging once for the current process."""
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s", force=True)

