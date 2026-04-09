from __future__ import annotations

import logging


def get_logger(name: str) -> logging.Logger:
    """Create or retrieve a configured logger.

    Args:
        name: Logger name.

    Returns:
        Configured logger instance.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    return logging.getLogger(name)
