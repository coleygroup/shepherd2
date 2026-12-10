#!/usr/bin/env python
"""Charge and protomer evaluation of generated molecules.

Runs on the output of ``generate.py --evaluate`` (``combined_rowwise.pkl`` and
``references.pkl``). For every relaxed sample it records whether its formal charge
matches the reference (``charge_match``) and, per protonation method, whether the
sample is one of the method's enumerated protomers/tautomers of itself at the given pH
(``in_<method>_protomer_dist``). ``charge_and_tautomer_<method>`` is both at once.
Rates are over samples that are valid after relaxation.

Methods:
    molscrub              molscrub tautomer/protomer enumeration (shepherd-score)
    dimorphite            all Dimorphite-DL protomers (``pip install dimorphite-dl``)
    dimorphite_corrected  the single plausibility-corrected Dimorphite-DL state
                          (dimorphite_correction.py, from PatWalters/protonate_utils)
    chemaxon              ChemAxon dominant tautomer distribution (needs a license
                          and --cxcalc/--molconvert)

Every method neutralizes the molecule before enumerating. Results go to
``<output-dir>/protomer_rowwise.pkl`` (same rows as ``combined_rowwise.pkl``) and
``<output-dir>/protomer_summary.json``. Methods already in an existing
``protomer_rowwise.pkl`` are skipped unless --overwrite is given.

Example
-------
    python generate.py --model max --molblock-charges refs.pkl --charge -1 --evaluate --output-dir out/
    python examples/experiments/protomer_evals/run_protomer_evals.py --output-dir out/ \
        --methods molscrub dimorphite dimorphite_corrected
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import pickle
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from tqdm import tqdm

METHODS = ("molscrub", "dimorphite", "dimorphite_corrected", "chemaxon")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", type=Path, required=True,
        help="generate.py output directory; results are written here")
    parser.add_argument("--rowwise", type=Path,
        help="Rowwise results (default: <output-dir>/combined_rowwise.pkl)")
    parser.add_argument("--references", type=Path,
        help="(molblock, charges) list for the reference charges "
        "(default: <output-dir>/references.pkl; unused if --rowwise has ref_charge)")
    parser.add_argument("--methods", nargs="+", choices=METHODS,
        default=["molscrub", "dimorphite_corrected"])
    parser.add_argument("--ph", type=float, default=7.4)
    parser.add_argument("--num-workers", type=int, default=mp.cpu_count())
    parser.add_argument("--cxcalc", help="ChemAxon cxcalc executable")
    parser.add_argument("--molconvert", help="ChemAxon molconvert executable")
    parser.add_argument("--chemaxon-license", help="ChemAxon license file")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def molblock_to_mol(molblock):
    if not isinstance(molblock, str) or not molblock:
        return None
    return Chem.MolFromMolBlock(molblock, removeHs=False)


def reference_charges(df: pd.DataFrame, references_path: Path) -> pd.Series:
    with references_path.open("rb") as handle:
        entries = pickle.load(handle)
    charges = {}
    for index, entry in enumerate(entries):
        mol = molblock_to_mol(entry[0]) if entry is not None else None
        if mol is not None:
            charges[index] = Chem.GetFormalCharge(mol)
    # shepherd-jobs results name the reference column test_molecule_idx
    ref_col = "ref_ind" if "ref_ind" in df.columns else "test_molecule_idx"
    ref_charge = df[ref_col].map(charges)
    if ref_charge.isna().any():
        missing = sorted(df.loc[ref_charge.isna(), ref_col].unique().tolist())
        raise ValueError(f"no reference charge in {references_path} for references {missing}")
    return ref_charge


def protonate_dimorphite(smiles: str, ph: float) -> list[str]:
    """Every Dimorphite-DL protomer whose site pKa is within 1 unit of ``ph``."""
    from dimorphite_dl import protonate_smiles
    try:
        from loguru import logger
        logger.disable("dimorphite_dl")
    except ImportError:
        pass
    return protonate_smiles(smiles, ph_min=ph, ph_max=ph, precision=1.0, max_variants=128)


def enumerate_protomers(smiles: str, method: str, args: argparse.Namespace) -> list[str]:
    if method == "molscrub":
        from shepherd_score.protonation.molscrub_utils import tautomerize_molscrub
        return tautomerize_molscrub(smiles, pH=args.ph, neutralize=True)
    if method == "chemaxon":
        from shepherd_score.protonation.chemaxon_utils import tautomerize_chemaxon
        return tautomerize_chemaxon(
            smiles, args.cxcalc, args.molconvert, pH=args.ph, neutralize=True,
            verbose=False, chemaxon_license_path=args.chemaxon_license,
        )

    from shepherd_score.protonation.protonate import neutralize_atoms
    neutral = Chem.MolToSmiles(neutralize_atoms(Chem.MolFromSmiles(smiles)))
    if method == "dimorphite":
        return protonate_dimorphite(neutral, args.ph)
    if __package__:
        from .dimorphite_correction import protonate_smiles_string
    else:
        # Run as a standalone script: import the sibling module by path
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from dimorphite_correction import protonate_smiles_string
    return [protonate_smiles_string(neutral, ph=args.ph)]


def membership(smiles: str | None, method: str, args: argparse.Namespace) -> tuple:
    """Return ``(smiles in enumerated protomers, protomer count)``, or (NaN, NaN) on failure."""
    if smiles is None:
        return np.nan, np.nan
    _logs = rdBase.BlockLogs()
    # ChemAxon occasionally fails transiently (license / JVM), so it gets a retry
    for _ in range(2 if method == "chemaxon" else 1):
        try:
            canon_smiles = Chem.CanonSmiles(smiles)
            protomers = {Chem.CanonSmiles(p) for p in enumerate_protomers(smiles, method, args)}
            return canon_smiles in protomers, len(protomers)
        except Exception:  # noqa: BLE001 - a failed enumeration is a missing value
            pass
    return np.nan, np.nan


def run_method(smiles: list, method: str, args: argparse.Namespace) -> list[tuple]:
    task = partial(membership, method=method, args=args)
    workers = max(1, min(args.num_workers, len(smiles)))
    if workers == 1:
        return [task(s) for s in tqdm(smiles, desc=method)]
    chunksize = max(1, math.ceil(len(smiles) / (workers * 16)))
    with mp.get_context("spawn").Pool(workers) as pool:
        return list(tqdm(pool.imap(task, smiles, chunksize=chunksize),
                         total=len(smiles), desc=method))


def charge_columns(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in ("ref_ind", "reference_index", "sample_ind", "test_molecule_idx"):
        if col in df.columns:
            out[col] = df[col]
    if "ref_charge" in df.columns:
        out["ref_charge"] = df["ref_charge"]
    else:
        out["ref_charge"] = reference_charges(df, args.references)

    mols = df["molblocks_post_opt"].map(molblock_to_mol)
    out["smiles_post_opt"] = mols.map(
        lambda mol: Chem.MolToSmiles(Chem.RemoveHs(mol)) if mol is not None else None
    )
    out["charge_post_opt"] = mols.map(
        lambda mol: float(Chem.GetFormalCharge(mol)) if mol is not None else np.nan
    )
    valid = out["charge_post_opt"].notna()
    out["charge_match"] = np.where(valid, out["charge_post_opt"] == out["ref_charge"], np.nan)
    return out


def summarize(out: pd.DataFrame, methods) -> dict:
    valid = out["charge_post_opt"].notna()
    summary = {
        "n_samples": int(len(out)),
        "n_valid_post_opt": int(valid.sum()),
        "charge_match": float(out.loc[valid, "charge_match"].mean()),
    }
    for method in methods:
        in_dist = pd.to_numeric(out[f"in_{method}_protomer_dist"])
        summary[method] = {
            "n_failed": int((valid & in_dist.isna()).sum()),
            "in_protomer_dist": float(in_dist[valid].mean()),
            "charge_and_tautomer": float(out.loc[valid, f"charge_and_tautomer_{method}"].mean()),
        }
    return summary


def main(argv=None) -> int:
    args = parse_args(argv)
    args.rowwise = args.rowwise or args.output_dir / "combined_rowwise.pkl"
    args.references = args.references or args.output_dir / "references.pkl"
    if "chemaxon" in args.methods and not (args.cxcalc and args.molconvert):
        raise SystemExit("--methods chemaxon needs --cxcalc and --molconvert")

    df = pd.read_pickle(args.rowwise)
    out_path = args.output_dir / "protomer_rowwise.pkl"
    if out_path.exists() and not args.overwrite:
        out = pd.read_pickle(out_path)
        if not out.index.equals(df.index):
            raise SystemExit(f"{out_path} does not match {args.rowwise}; rerun with --overwrite")
    else:
        out = charge_columns(df, args)

    smiles = [s if isinstance(s, str) else None for s in out["smiles_post_opt"]]
    for method in args.methods:
        in_col = f"in_{method}_protomer_dist"
        if in_col in out.columns and not args.overwrite:
            print(f"Skipping {method}: already in {out_path}")
            continue
        results = run_method(smiles, method, args)
        out[in_col] = pd.Series([r[0] for r in results], index=out.index, dtype=object)
        out[f"n_{method}_protomers"] = [r[1] for r in results]
        both = out["charge_match"].notna() & out[in_col].notna()
        out[f"charge_and_tautomer_{method}"] = np.nan
        out.loc[both, f"charge_and_tautomer_{method}"] = (
            out.loc[both, "charge_match"].astype(bool) & out.loc[both, in_col].astype(bool)
        ).astype(float)
        # saved per method, so an interrupted run keeps the methods already done
        out.to_pickle(out_path)

    methods = [m for m in METHODS if f"in_{m}_protomer_dist" in out.columns]
    summary = summarize(out, methods)
    (args.output_dir / "protomer_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
