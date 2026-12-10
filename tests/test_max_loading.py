from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from shepherd import load_model
from shepherd.loader import checkpoint_manager, model_loader
from training.parameters.loader import load_params


@pytest.mark.parametrize("name,stem", [
    (None, "shepherd2/shepherd2-mosesaq"), ("moses", "shepherd2/shepherd2-mosesaq"),
    ("mosesaq", "shepherd2/shepherd2-mosesaq"), ("max", "shepherd2-max/shepherd2-max-zinc20-charge"),
    ("zinc", "shepherd2-max/shepherd2-max-zinc20-charge"),
])
@pytest.mark.parametrize("inference", [True, False])
def test_registry_through_public_loader(monkeypatch, tmp_path, name, stem, inference):
    checkpoint = tmp_path / "weights.ckpt"
    checkpoint.touch()
    download = Mock(return_value=str(checkpoint))
    monkeypatch.setattr(checkpoint_manager, "hf_hub_download", download)
    loader = Mock(return_value=SimpleNamespace(eval=Mock(), model=SimpleNamespace()))
    monkeypatch.setattr(model_loader.LightningModule, "load_from_checkpoint", loader)
    model = load_model(*([] if name is None else [name]), cache_dir=str(tmp_path),
                       device="cpu", inference_only=inference)
    variant = "inference" if inference else "resume"
    download.assert_called_once_with(repo_id="kabeywar/shepherd2", repo_type="model",
                                     filename=f"{stem}-{variant}.ckpt", force_download=False,
                                     cache_dir=str(tmp_path))
    assert not model.fast_inference_enabled
    load_model(local_checkpoint_path=str(checkpoint), device="cpu")
    assert download.call_count == 1
    assert Path(loader.call_args.args[0]) == checkpoint


@pytest.mark.parametrize("config,lmax,charge", [
    ("base.yaml", 1, False), ("shepherd2-max-zinc20-charge.yaml", 2, True),
])
def test_model_config(config, lmax, charge):
    params = load_params(config)
    assert params["charge_conditioning"]["enabled"] is charge
    assert params["lmax"] == params["mmax"] == params.get("joint_mixer_lmax", 1) == lmax
    for channel in params["explicit_diffusion_variables"]:
        encoder = params[channel]["decoder"]["encoder"]
        assert encoder["lmax"] == encoder["mmax"] == lmax
