"""Evaluate REOS (Glaxo/Dundee) alerts and ChEMBL ring coverage on relaxed molecules.

Inspired by the FlowMol3 evaluations, this benchmark counts at most one error
per molecule for each metric, even when multiple alerts or unseen ring systems
are present. The rowwise output also records the number of distinct REOS alerts.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase


EVAL_VERSION = 2
ID_COLUMNS = ("ref_ind", "reference_index", "sample_ind", "test_molecule_idx")


def load_filters():
    try:
        from useful_rdkit_utils.reos import REOS
        from useful_rdkit_utils.ring_systems import RingSystemLookup
    except ImportError as exc:
        raise SystemExit("REOS/OOD evaluation requires 'uv pip install useful_rdkit_utils'") from exc

    rules = REOS(active_rules=["Glaxo", "Dundee"]).active_rule_df
    columns = ["rule_set_name", "description", "pat", "max"]
    return list(rules[columns].itertuples(index=False, name=None)), RingSystemLookup()


def evaluate_mol(mol, rules, lookup) -> tuple:
    """Several SMARTS can identify the same alert within one rule set."""
    alerts = {
        (rule_set, description)
        for rule_set, description, pat, maximum in rules
        if len(mol.GetSubstructMatches(pat)) > maximum
    }
    try:
        ood = float(any(freq == 0 for _, freq in lookup.process_mol(mol)))
    except Exception as exc:
        # The benchmark marks failed ring lookups as absent from ChEMBL.
        return float(bool(alerts)), len(alerts), 1., f"rings:{type(exc).__name__}"
    return float(bool(alerts)), len(alerts), ood, ""


def evaluate(df: pd.DataFrame) -> pd.DataFrame:
    rules, lookup = load_filters()
    col = "molblocks_post_opt" if "molblocks_post_opt" in df else "molblocks"
    rows = []
    for block in df[col]:
        with rdBase.BlockLogs():
            # Degree-based SMARTS depend on the explicit hydrogens in the input.
            mol = Chem.MolFromMolBlock(block, removeHs=False) if isinstance(block, str) else None
        if mol is None:
            rows.append((None, np.nan, np.nan, np.nan, "molblock_parse_failed"))
            continue
        rows.append((Chem.MolToSmiles(mol), *evaluate_mol(mol, rules, lookup)))

    out = df[[col for col in ID_COLUMNS if col in df]].copy()
    columns = ["smiles_post_opt", "reos_flag", "reos_count", "ood_ring", "structural_error"]
    out[columns] = pd.DataFrame(rows, index=df.index, columns=columns)
    return out


def summarize(out: pd.DataFrame) -> dict:
    return {
        "n_samples": len(out),
        "n_valid_post_opt": int(out["smiles_post_opt"].notna().sum()),
        "n_reos": int(out["reos_flag"].count()),
        "n_ood": int(out["ood_ring"].count()),
        "flag_rate": float(out["reos_flag"].mean()) if out["reos_flag"].count() else None,
        "ood_rate": float(out["ood_ring"].mean()) if out["ood_ring"].count() else None,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rowwise", type=Path,
        help="Rowwise results (default: <output-dir>/combined_rowwise.pkl)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    df = pd.read_pickle(args.rowwise or args.output_dir / "combined_rowwise.pkl")
    out_path = args.output_dir / "reos_ood_rowwise.pkl"
    # Different benchmark runs often have identical RangeIndex values.
    block_col = "molblocks_post_opt" if "molblocks_post_opt" in df else "molblocks"
    columns = [col for col in ID_COLUMNS if col in df] + [block_col]
    hashes = pd.util.hash_pandas_object(df[columns], index=True)
    input_hash = hashlib.sha256(hashes.values.tobytes()).hexdigest()
    out = pd.read_pickle(out_path) if out_path.exists() and not args.overwrite else None
    if out is not None and out.attrs.get("eval_version") == EVAL_VERSION:
        if out.attrs.get("input_hash") != input_hash or not out.index.equals(df.index):
            raise SystemExit(f"{out_path} does not match input rows. Rerun with --overwrite")
    else:
        out = evaluate(df)
        out.attrs.update(input_hash=input_hash, eval_version=EVAL_VERSION)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out.to_pickle(out_path)

    summary = json.dumps(summarize(out), indent=2)
    (args.output_dir / "reos_ood_summary.json").write_text(summary + "\n")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
