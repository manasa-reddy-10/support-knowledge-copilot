import logging
from src.logging_config import configure_logging

def test_configure_logging_sets_level():
    configure_logging(logging.DEBUG)
    assert logging.getLogger().level == logging.DEBUG

