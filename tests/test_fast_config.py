import json
import os
import subprocess
import sys

from shepherd.fast_inference.tune.config_file import load_env, write_config


def test_tuner_config_in_fresh_process(tmp_path):
    path = tmp_path / "tuned.json"
    knobs = {"SHEPHERD_FAST_FFN": "0", "SHEPHERD_FAST_RBF": "1"}
    write_config(path, env=knobs, model="max", gpu={"name": "test GPU"})
    assert load_env(path) == knobs
    env = {**os.environ, "SHEPHERD_FAST_CONFIG": str(path), "SHEPHERD_FAST_RBF": "0"}
    env.pop("SHEPHERD_FAST_FFN", None)
    script = """
import json, os
import shepherd.fast_inference
print(json.dumps([os.environ['SHEPHERD_FAST_FFN'], os.environ['SHEPHERD_FAST_RBF']]))
"""
    proc = subprocess.run([sys.executable, "-c", script], env=env, check=True, capture_output=True, text=True)
    assert json.loads(proc.stdout) == ["0", "0"]
    proc = subprocess.run([sys.executable, "-m", "shepherd.fast_inference.tune", "env", str(path)],
                          env=env, check=True, capture_output=True, text=True)
    assert proc.stdout.splitlines() == [f"export {k}={v}" for k, v in knobs.items()]
