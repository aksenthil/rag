import os
import logging
from logging.handlers import RotatingFileHandler
from typing import Optional

_LOGGER_INITIALIZED = False


def ensure_log_setup(log_dir: str) -> None:
	global _LOGGER_INITIALIZED
	if _LOGGER_INITIALIZED:
		return
	os.makedirs(log_dir, exist_ok=True)
	log_path = os.path.join(log_dir, "app.log")

	logger = logging.getLogger()
	logger.setLevel(logging.INFO)

	# File handler with rotation
	fh = RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
	fh.setLevel(logging.INFO)
	fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
	logger.addHandler(fh)

	# Console handler for dev
	ch = logging.StreamHandler()
	ch.setLevel(logging.INFO)
	ch.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
	logger.addHandler(ch)

	_LOGGER_INITIALIZED = True


def get_logger(name: Optional[str] = None) -> logging.Logger:
	return logging.getLogger(name if name else __name__)


def tail_log(log_dir: str, lines: int = 200) -> str:
	log_path = os.path.join(log_dir, "app.log")
	if not os.path.exists(log_path):
		return ""
	try:
		with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
			content = f.readlines()
		return "".join(content[-lines:])
	except Exception:
		return ""


def clear_log_file(log_dir: str) -> None:
	log_path = os.path.join(log_dir, "app.log")
	try:
		with open(log_path, "w", encoding="utf-8") as f:
			f.write("")
	except Exception:
		pass


