"""Configuration loading shared by the UI, agent and evaluation entry points."""

import os
from pathlib import Path
from typing import Optional

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def load_config(path: Optional[str] = None) -> dict:
    """Load the YAML config, then apply environment overrides.

    ``RAG_CONFIG`` selects a different config file and ``OLLAMA_BASE_URL``
    overrides the Ollama server (needed inside Docker, where ``localhost`` is
    the container rather than the host running Ollama).
    """
    config_path = Path(path or os.environ.get("RAG_CONFIG") or DEFAULT_CONFIG_PATH)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if os.environ.get("OLLAMA_BASE_URL"):
        config["ollama_base_url"] = os.environ["OLLAMA_BASE_URL"]
    return config
