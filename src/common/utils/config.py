from pathlib import Path
import yaml
from copy import deepcopy


class Config:
    """
    Lightweight, read-only configuration wrapper.
    """

    def __init__(self, cfg_dict: dict):
        if not isinstance(cfg_dict, dict):
            raise TypeError("Config must be initialized with a dict")
        self._cfg = cfg_dict

    def get(self, key, default=None):
        return self._cfg.get(key, default)

    def __getitem__(self, key):
        return self._cfg[key]

    def to_dict(self) -> dict:
        """
        Return a deep copy of the underlying config dictionary.
        Safe for serialization (YAML/JSON).
        """
        return deepcopy(self._cfg)

    def __repr__(self):
        return f"Config({self._cfg})"


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)

    if not isinstance(cfg_dict, dict):
        raise ValueError("Config file must contain a YAML mapping (dict)")

    return Config(cfg_dict)
