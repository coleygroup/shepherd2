import json
from pathlib import Path

import pandas as pd
import pytest
from rdkit import Chem


def test_reos_ood_evaluation(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/experiments"))
    from reos_ood_evals import run_reos_ood_evals as reos

    class Lookup:
        def process_mol(self, mol):
            if mol.GetNumAtoms() == 1:
                raise ValueError
            if mol.GetRingInfo().NumRings():
                return [("C1CC1", 10), ("C1CCC1", 0)]
            return []

    rules = [("Glaxo", "oxygen", Chem.MolFromSmarts("O"), 1),
             ("Dundee", "carbon", Chem.MolFromSmarts("C"), 2)]
    monkeypatch.setattr(reos, "load_filters", lambda: (rules, Lookup()))
    blocks = [Chem.MolToMolBlock(Chem.MolFromSmiles(s)) for s in ("CO", "OCCCO", "C1CC1", "C")]
    df = pd.DataFrame({"molblocks_post_opt": blocks + [blocks[0], None, "bad"]},
                      index=[5, 4, 3, 2, 1, 0, 6])
    df.to_pickle(tmp_path / "combined_rowwise.pkl")
    reos.main(["--output-dir", str(tmp_path)])
    out = pd.read_pickle(tmp_path / "reos_ood_rowwise.pkl")
    assert out.index.equals(df.index)
    assert out["reos_count"].iloc[:5].tolist() == [0, 2, 1, 0, 0]
    assert out["ood_ring"].iloc[:3].tolist() == [0, 0, 1]
    assert out.loc[2, "ood_ring"] == 1
    assert out.loc[2, "structural_error"] == "rings:ValueError"
    assert out[["reos_flag", "ood_ring"]].iloc[-2:].isna().all().all()
    summary = json.loads((tmp_path / "reos_ood_summary.json").read_text())
    assert summary == dict(n_samples=7, n_valid_post_opt=5, n_reos=5, n_ood=5,
                           flag_rate=0.4, ood_rate=0.4)
    assert reos.summarize(out.iloc[-2:])["flag_rate"] is None

    df.loc[5, "molblocks_post_opt"] = blocks[1]
    df.to_pickle(tmp_path / "combined_rowwise.pkl")
    with pytest.raises(SystemExit, match="--overwrite"):
        reos.main(["--output-dir", str(tmp_path)])
    reos.main(["--output-dir", str(tmp_path), "--overwrite"])
    assert pd.read_pickle(tmp_path / "reos_ood_rowwise.pkl").loc[5, "reos_count"] == 2


def test_explicit_hydrogens_and_duplicate_alerts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/experiments"))
    from reos_ood_evals import run_reos_ood_evals as reos

    class Lookup:
        def process_mol(self, mol):
            return []

    chain = Chem.MolFromSmarts("[R0;D2][R0;D2][R0;D2][R0;D2]")
    rules = [
        ("Dundee", "chain", chain, 0),
        ("Dundee", "chain", Chem.MolFromSmarts("[D2]"), 0),
        ("Glaxo", "chain", chain, 0),
    ]
    monkeypatch.setattr(reos, "load_filters", lambda: (rules, Lookup()))
    mol = Chem.MolFromSmiles("CCCCCC")
    blocks = [Chem.MolToMolBlock(m) for m in (Chem.AddHs(mol), mol)]
    out = reos.evaluate(pd.DataFrame({"molblocks": blocks}))
    assert out["reos_flag"].tolist() == [0., 1.]
    assert out["reos_count"].tolist() == [0, 2]
