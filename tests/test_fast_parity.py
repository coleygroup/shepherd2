"""Release checks for CUDA/Triton. SHEPHERD_REQUIRE_CUDA=1 makes missing hardware fail."""
import os

import numpy as np
import pytest
import torch

from shepherd import load_model
from shepherd.interaction_profile import InteractionProfile


@pytest.fixture(scope="module", params=[("mosesaq", 1), ("max", 2)], ids=["lmax1", "lmax2"])
def checkpoint(request):
    reason = "release parity requires an NVIDIA CUDA device with compute capability >= 8.0"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        if os.environ.get("SHEPHERD_REQUIRE_CUDA") == "1":
            pytest.fail(reason)
        pytest.skip(reason)
    name, degree = request.param
    model = load_model(name, local_checkpoint_path=os.environ.get(f"SHEPHERD_{name.upper()}_CHECKPOINT"),
                       device="cuda")
    assert model.params["lmax"] == degree
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    # Eager comparison uses the same edge-frame RNG in both encoders. The custom
    # Triton ops still execute. torch.compile can generate a different RNG stream.
    try:
        with torch._dynamo.config.patch(disable=True):
            yield model, degree
    finally:
        model.disable_fast_inference()
        torch.set_float32_matmul_precision(precision)


def test_encoder_cutoff_parity(checkpoint):
    from shepherd.fast_inference import disable
    from shepherd.fast_inference.tune import harness
    from shepherd.fast_inference.tune.__main__ import encoder_accuracy

    model, degree = checkpoint
    try:
        calls = harness.capture(model, 1, 12, 3, fractions=(0,), num_steps=3,
                                early_stop=1, charge=1 if degree == 2 else None)
        assert {c["encoder"] for c in calls} == set(harness.encoders(model))
        for call in calls:
            kwargs = call["kwargs"]
            cutoff = harness.encoders(model)[call["encoder"]].cutoff
            distance = kwargs["edge_distance"]
            vectors = kwargs["edge_distance_vec"]
            # Retain the captured edge directions. Exercise live, boundary and pruned edges.
            distance[:3] = distance.new_tensor([.9 * cutoff, cutoff, 1.1 * cutoff])
            vectors[:3] = torch.nn.functional.normalize(vectors[:3], dim=-1) * distance[:3, None]
        # Compare against FP32. Mixed-precision kernels get 4x the reference TF32
        # relative-L2 error or 0.002 when the TF32 rounding floor is negligible.
        checks = encoder_accuracy(model, calls, degree, {}, tol_ratio=4, tol_abs=.002)
        for check in checks:
            assert check.ok, check
    finally:
        disable(model)


@pytest.mark.parametrize("mode", ["unconditional", "conditional", "composition"])
def test_fixed_noise_step_and_restoration(checkpoint, mode):
    from shepherd.comp_inference import sampler as comp
    from shepherd.inference import sampler
    model, degree = checkpoint
    rng = np.random.default_rng(15)
    count = model.params["dataset"]["x3"]["num_points"]
    profile = InteractionProfile(surface=rng.normal(size=(count, 3)),
                                 electrostatics=rng.normal(size=count), n_atoms=12, pharm_types=np.array([0, 1]),
                                 pharm_positions=rng.normal(size=(2, 3)), pharm_directions=np.eye(3)[:2])
    methods = (sampler.generate_edm_unconditional, sampler.generate_edm_conditional, comp.generate_composition)
    encoder = model.lightning_module.model.x1_decoder_encoder

    def run():
        # Identical initial Gaussian noise and edge frames, one ODE update with no churn.
        torch.manual_seed(177)
        np.random.seed(177)
        kw = dict(batch_size=1, N_x1=12, N_x4=3, num_steps=8, early_stop_edm=1,
                  sigma_max=4., sigma_min=.02, rho=4., shepherd_pred=False, verbose=False)
        if degree == 2:
            kw["charge"] = -1
        if mode == "composition":
            samples = model.generate_composition(**kw, profiles=[profile], weights_conditions=np.array([.7]))
        else:
            samples = model.generate(**kw, condition=profile if mode == "conditional" else None)
        return { (channel, field): arr for channel, fields in samples[0].items() if isinstance(fields, dict)
                 for field, arr in fields.items() if isinstance(arr, np.ndarray) and arr.dtype.kind == "f" }

    reference = run()
    try:
        model.enable_fast_inference()
        assert model.fast_inference_enabled
        fast = run()
    finally:
        model.disable_fast_inference()
    assert not model.fast_inference_enabled
    assert model.lightning_module.model.x1_decoder_encoder is encoder
    assert methods == (sampler.generate_edm_unconditional, sampler.generate_edm_conditional, comp.generate_composition)
    restored = run()
    assert ("x1", "positions") in reference and ("x3", "charges") in reference
    assert reference.keys() == fast.keys() == restored.keys()
    for key, arr in reference.items():
        assert all(np.isfinite(x[key]).all() for x in [reference, fast, restored]), key
        # Coordinate/ESP magnitudes differ. Use RMS error scaled by the reference RMS
        # (floor 1) for one mixed-precision step, and a tighter same-FP32 repeat check.
        for output, tolerance in [(fast, .01), (restored, .001)]:
            rms = np.sqrt(np.mean(np.square(output[key] - arr)))
            assert rms <= tolerance * max(1., np.sqrt(np.mean(arr ** 2))), (key, rms)
