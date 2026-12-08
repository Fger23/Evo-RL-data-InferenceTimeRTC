"""Reliable CLI logging even when imported libraries configured root logging."""

import logging
from datetime import datetime
from pathlib import Path


def configure_logging(role: str, log_file: str | None = None) -> Path:
    path = Path(log_file) if log_file else Path("logs") / f"rtc_{role}_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")],
        force=True,
    )
    logging.getLogger(__name__).info("RTC log file: %s", path)
    return path
