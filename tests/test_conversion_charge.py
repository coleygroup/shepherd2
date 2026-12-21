"""The charge conversion tries first is the charge the sampler conditioned on.

``generate.conversion_charge`` decides which net charge bond perception should try
ahead of the default 0, +1, -1, +2, -2 order, and
``shepherd.inference.utils._resolve_net_charge`` decides which net charge the
sampler conditions on. They are separate pieces of code reading the same inputs,
so these pin them against each other: if one gains a rule the other lacks,
generated samples would be converted at a charge they were not generated at.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generate import conversion_charge  # noqa: E402
from shepherd.inference.utils import _resolve_net_charge  # noqa: E402

CHARGED_PARAMS = {"charge_conditioning": {"enabled": True}}
NEUTRAL_PARAMS = {"charge_conditioning": {"enabled": False}}


def _profile(smiles):
    return SimpleNamespace(mol=None if smiles is None else Chem.MolFromSmiles(smiles))


# (smiles, --charge, net charge the sampler conditions on)
CASES = [
    ("CCO", None, 0),  # neutral reference, no override
    ("CC(=O)[O-]", None, -1),  # charge read off the reference
    ("CC[NH3+]", None, 1),
    ("[O-]C(=O)CC(=O)[O-]", None, -2),
    ("CCO", 1, 1),  # --charge overrides a neutral reference
    ("CC(=O)[O-]", 0, 0),  # explicit zero is an override, not "unset"
    ("CC[NH3+]", -2, -2),
    (None, None, 0),  # no reference molecule at all
]


@pytest.mark.parametrize("smiles, charge, expected", CASES)
def test_conversion_charge_matches_the_sampler_target(smiles, charge, expected):
    profile = _profile(smiles)
    model = SimpleNamespace(params=CHARGED_PARAMS)
    args = SimpleNamespace(charge=charge)

    sampler_target = _resolve_net_charge(charge, 3, CHARGED_PARAMS, condition=profile)

    assert sampler_target.tolist() == [float(expected)] * 3
    assert conversion_charge(model, profile, args) == expected


@pytest.mark.parametrize("smiles", ["CCO", "CC(=O)[O-]", None])
def test_uncharge_conditioned_model_leaves_conversion_unbiased(smiles):
    """Without charge conditioning nothing was conditioned on, so nothing is tried first."""
    profile = _profile(smiles)
    model = SimpleNamespace(params=NEUTRAL_PARAMS)
    args = SimpleNamespace(charge=None)

    sampler_target = _resolve_net_charge(None, 2, NEUTRAL_PARAMS, condition=profile)

    assert sampler_target.tolist() == [0.0, 0.0]
    assert conversion_charge(model, profile, args) is None


def test_conversion_charge_is_an_int_not_a_numpy_scalar():
    """It is passed to a multiprocessing pool and into shepherd-score's ChargeSpec."""
    charge = conversion_charge(
        SimpleNamespace(params=CHARGED_PARAMS),
        _profile("CC(=O)[O-]"),
        SimpleNamespace(charge=None),
    )
    assert type(charge) is int
