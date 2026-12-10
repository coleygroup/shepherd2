import json
import pickle
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from shepherd.interaction_profile import InteractionProfile


@pytest.mark.parametrize("disable,supports_charge,targets,expected", [
    (False, True, [1, 0], [1, 0]),
    (True, True, [0, 0], [None, None]),
    (False, False, [None, None], [None, None]),
])
def test_zinc_benchmark_charge_and_summaries(monkeypatch, tmp_path, disable, supports_charge, targets, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/experiments"))
    import run_zinc20_benchmark as bench
    from protomer_evals import run_protomer_evals as protomers

    blocks = [Chem.MolToMolBlock(Chem.MolFromSmiles(s)) for s in ("C[NH3+]", "CO")]
    refs = tmp_path / "refs.pkl"
    refs.write_bytes(pickle.dumps([(block, np.zeros(2)) for block in blocks]))
    out = tmp_path / "results"
    argv = ["benchmark", "--output-dir", str(out), "--test-path", str(refs), "--device", "cpu",
            "--batch-size", "1", "--eval-workers", "1", "--protomer-methods", "molscrub"]
    monkeypatch.setattr(sys, "argv", argv + (["--no-charge-conditioning"] if disable else []))
    calls, scores = [], []

    def generate(*, charge, **kwargs):
        calls.append(charge)
        return [blocks[len(calls) - 1]]

    def extract(mol, **kwargs):
        return InteractionProfile(mol=mol, n_atoms=2)

    class Scorer:
        def __init__(self, block, expected_charge=None):
            scores.append(expected_charge)
            self.block = block

        def evaluate(self, **kwargs):
            pass

        def to_pandas(self):
            cols = dict.fromkeys(("graph_similarities_post_opt", "sims_surf_target_relax_optimal",
                "sims_esp_target_relax_optimal", "sims_pharm_target_relax_optimal",
                "strain_energies", "SA_scores_post_opt", "QEDs_post_opt"), .1)
            return pd.Series(dtype=float), pd.DataFrame([dict(cols, molblocks_post_opt=self.block)])

    model = SimpleNamespace(params={"charge_conditioning": {"enabled": supports_charge}},
                            generate=generate, to_shepherd_score_inputs=lambda samples, **kw: {"block": samples[0]})
    monkeypatch.setattr(bench, "load_model", lambda **kwargs: model)
    monkeypatch.setattr(bench, "extract_interaction_profile", extract)
    monkeypatch.setattr(bench, "ConditionalEvalPipeline", Scorer)
    # Run worker functions inline so their calls and exceptions are visible to this test.
    pool = SimpleNamespace(imap_unordered=lambda fn, items, chunksize: map(fn, items))
    monkeypatch.setattr(bench.mp, "get_context", lambda _: SimpleNamespace(Pool=lambda workers: nullcontext(pool)))
    monkeypatch.setattr(protomers, "enumerate_protomers", lambda smiles, method, args: [smiles])
    bench.main()
    assert calls == targets and scores == expected
    combined = pd.read_pickle(out / "combined_results.pkl")
    assert combined["reference_index"].tolist() == [0, 1]
    assert combined["ref_charge"].tolist() == [1, 0]
    stats = json.loads((out / "combined_results_stats.json").read_text())
    assert stats["total_samples"] == 2 and stats["num_valid_samples_charged_refs"] == 1
    assert stats["charge_match_rate"] == 1.
    summary = json.loads((out / "protomer_summary.json").read_text())
    assert summary["n_valid_post_opt"] == summary["n_samples"] == 2
    assert summary["molscrub"] == {"n_failed": 0, "charge_and_tautomer": 1., "in_protomer_dist": 1.}
