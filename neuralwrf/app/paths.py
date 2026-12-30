"""Where the application keeps its own files and the user's runs."""
import os
import sys
from pathlib import Path


def config_dir() -> Path:
    if os.environ.get("NEURALWRF_HOME"):
        d = Path(os.environ["NEURALWRF_HOME"]) / "settings"
    elif sys.platform == "win32":
        d = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "NeuralWRF" / "settings"
    elif sys.platform == "darwin":
        d = Path.home() / "Library/Application Support/NeuralWRF/settings"
    else:
        d = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "neuralwrf"
    d.mkdir(parents=True, exist_ok=True)
    return d


def runs_dir() -> Path:
    """Results stay in the home folder and survive an uninstall."""
    root = Path(os.environ["NEURALWRF_HOME"]) if os.environ.get("NEURALWRF_HOME") else Path.home() / "NeuralWRF"
    d = root / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d
