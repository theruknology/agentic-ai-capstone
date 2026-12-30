import logging
import sys
import time
from functools import wraps

logger = logging.getLogger("cv_screener")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(handler)


def log_latency(func):
    """Log how long a function took, including when it fails."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            logger.info("%s took %.2fs", func.__name__, time.perf_counter() - start)

    return wrapper
