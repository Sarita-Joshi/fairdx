import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_GLOBAL_LOGGER = None

def setup_logger(log_file: str, level=logging.INFO):
    """
    Create a SINGLE shared logger for the entire experiment.
    - Writes to console + one rotating log file
    - Ensures only 1 logger instance is ever created
    """

    global _GLOBAL_LOGGER
    if _GLOBAL_LOGGER is not None:
        return _GLOBAL_LOGGER

    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("fairdx")
    logger.setLevel(level)

    # -------- Console Handler --------
    console = logging.StreamHandler()
    console.setLevel(level)
    console_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(message)s",
        "%Y-%m-%d %H:%M:%S"
    )
    console.setFormatter(console_fmt)

    # -------- File Handler --------
    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=3
    )
    file_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s (%(name)s) - %(message)s",
        "%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(file_fmt)

    logger.addHandler(console)
    logger.addHandler(file_handler)

    logger.propagate = False
    _GLOBAL_LOGGER = logger
    return logger
