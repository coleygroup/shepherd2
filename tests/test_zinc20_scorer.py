"""Release dependency smoke. Run with SHEPHERD_TEST_SCORER=1 and shepherd-score>=1.4.1."""
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("SHEPHERD_TEST_SCORER") != "1", reason="requires xTB and the minimum scorer release")
def test_charged_reference_with_real_scorer():
    from importlib.metadata import version
    from shepherd import ShepherdModel
    from shepherd.interaction_profile import extract_interaction_profile
    from shepherd_score.evaluations.evaluate.pipelines import ConditionalEvalPipeline

    from packaging.version import Version

    # base_version: a pre-release of the floor still carries the API this exercises
    installed = Version(Version(version("shepherd-score")).base_version)
    assert installed >= Version("1.4.1"), f"shepherd-score {installed} is below 1.4.1"
    path = Path(__file__).resolve().parents[1] / "data/conformers/zinc20/zinc20_test_molblock_charges.pkl"
    with path.open("rb") as f:
        references = pickle.load(f)
    for block, charges in references:
        mol = Chem.MolFromMolBlock(block, removeHs=False)
        charge = Chem.GetFormalCharge(mol)
        if charge:
            break
    assert charge
    profile = extract_interaction_profile(mol, partial_charges=charges, xtb_optimize=False)
    sample = {"x1": {"positions": profile.mol.GetConformer().GetPositions(),
                     "atoms": np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()])}}
    model = ShepherdModel(SimpleNamespace(params={"dataset": {}}))
    kwargs = model.to_shepherd_score_inputs([sample], condition=profile, partial_charges=charges)
    pipeline = ConditionalEvalPipeline(**kwargs, expected_charge=charge)
    pipeline.evaluate(num_workers=1, num_processes=1, timeout_minutes=5)
    block = pipeline.to_pandas()[1].iloc[0]["molblocks_post_opt"]
    assert Chem.GetFormalCharge(Chem.MolFromMolBlock(block, removeHs=False)) == charge
