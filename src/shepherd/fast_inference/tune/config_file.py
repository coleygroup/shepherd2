"""Portable JSON format shared by the tuner and the inference loader."""
import json
from pathlib import Path


def load_env(path: str) -> dict[str, str]:
    """The environment variables of a config file: {"env": {...}} or a flat {"SHEPHERD_...": ...}."""
    with Path(path).expanduser().open() as f:
        d = json.load(f)
    env = d.get("env", d)
    bad = [k for k in env if not (k.startswith("SHEPHERD_") and k.isascii() and k.isidentifier())]
    if bad:
        raise ValueError(f"{path}: not SHEPHERD_* variables: {bad}")
    return {k: str(v) for k, v in env.items()}


def write_config(path, *, env, **metadata):
    with open(path, "w") as f:
        json.dump({"env": env, **metadata}, f, indent=1)
        f.write("\n")
