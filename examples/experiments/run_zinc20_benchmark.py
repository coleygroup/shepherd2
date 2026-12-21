#!/usr/bin/env python
"""Generate and evaluate the ZINC20 conditional benchmark with net-charge conditioning.

Full conditional generation (inpainting on the complete interaction profile) only; the
scaffold and pharmacophore-prioritization modes of ``run_moses_benchmark.py`` are not
included here. Otherwise it mirrors that script, with three differences:

* References come from ``data/conformers/zinc20/zinc20_test_molblock_charges.pkl`` and
  the default checkpoint is ShEPhERD-2 Max (``--model-type max``).
* When the checkpoint is charge-conditioned, each reference's formal charge is passed to
  ``model.generate(charge=...)`` as the target net charge. ``--no-charge-conditioning``
  turns this off (the model then defaults to neutral).
* The same target charge is passed to shepherd-score's ``ConditionalEvalPipeline`` as
  ``expected_charge``, so it is tried first when the generated atoms are converted to a
  molecule. This needs a shepherd-score that accepts ``expected_charge``.

After the results are combined, the charge / protomer evaluation from
``protomer_evals/run_protomer_evals.py`` runs on ``combined_results.pkl`` (``--protomer-methods``,
default molscrub and dimorphite_corrected; ``--skip-protomer-evals`` to skip it),
writing ``protomer_rowwise.pkl`` and ``protomer_summary.json``.
"""

from __future__ import annotations

import os
import tempfile
import argparse
import inspect
import json
import multiprocessing as mp
import pickle
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
import torch
from tqdm import tqdm

from shepherd import load_model
from shepherd.interaction_profile import extract_interaction_profile, InteractionProfile
from shepherd_score.evaluations.evaluate.pipelines import ConditionalEvalPipeline
from shepherd.inference.sampler import GeneratedSample

# Sibling package; importable because Python puts this script's directory on sys.path
from protomer_evals import METHODS as PROTOMER_METHODS
from protomer_evals import main as run_protomer_evals

os.environ.setdefault("TMPDIR", tempfile.gettempdir())

torch.set_float32_matmul_precision("high")

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "conformers" / "zinc20"
TEST_PATH = DATA_DIR / "zinc20_test_molblock_charges.pkl"
MODE = "conditional"
MOLECULE_IDX_COLUMN = "reference_index"


def require_expected_charge_support() -> None:
    """Fail early, before generation, if shepherd-score cannot take ``expected_charge``."""
    if "expected_charge" not in inspect.signature(ConditionalEvalPipeline.__init__).parameters:
        raise RuntimeError(
            "The installed shepherd-score's ConditionalEvalPipeline does not accept "
            "expected_charge=...; install a shepherd-score version with expected-charge "
            "support, or pass --no-charge-conditioning."
        )


def is_charge_conditioned(model) -> bool:
    return bool(model.params.get("charge_conditioning", {}).get("enabled", False))


def _json_median(values) -> float:
    return float(np.nanmedian(values))


def _formal_charge(molblock) -> float:
    if not isinstance(molblock, str):
        return np.nan
    mol = Chem.MolFromMolBlock(molblock, removeHs=False)
    return np.nan if mol is None else float(Chem.GetFormalCharge(mol))


def add_charge_columns(combined_df: pd.DataFrame) -> pd.DataFrame:
    """Add the relaxed sample's formal charge and whether it matches the reference."""
    if combined_df.empty:
        return combined_df
    blocker = rdBase.BlockLogs()
    try:
        sample_charge = combined_df["molblocks_post_opt"].map(_formal_charge)
    finally:
        del blocker
    match = (sample_charge == combined_df["ref_charge"]).astype(float)
    match[sample_charge.isna()] = np.nan
    return combined_df.assign(charge_post_opt=sample_charge, charge_match=match)


def calculate_summary_statistics(combined_df: pd.DataFrame) -> dict:
    """Summary statistics."""
    total_samples = int(len(combined_df))
    valid_post = (
        int((~combined_df["molblocks_post_opt"].isna()).sum()) if total_samples else 0
    )
    validity_post_rate = float(valid_post / total_samples) if total_samples > 0 else 0.0

    non_nan_df = combined_df.dropna(subset=["molblocks_post_opt"])
    filtered_df = non_nan_df[(non_nan_df["graph_similarities_post_opt"] <= 0.3)]

    stats = {
        "total_samples": total_samples,
        "validity_rate": validity_post_rate,
        "graph_similarity": _json_median(combined_df["graph_similarities_post_opt"]),
        "surface_similarity": _json_median(filtered_df["sims_surf_target_relax_optimal"]),
        "esp_similarity": _json_median(filtered_df["sims_esp_target_relax_optimal"]),
        "pharm_similarity": _json_median(filtered_df["sims_pharm_target_relax_optimal"]),
        "strain_energy": _json_median(combined_df["strain_energies"]),
        "SA_score": _json_median(combined_df["SA_scores_post_opt"]),
        "QED": _json_median(combined_df["QEDs_post_opt"]),
    }

    # Charge agreement over valid (post-opt) samples, overall and for charged references
    charged = non_nan_df[non_nan_df["ref_charge"] != 0]
    stats.update({
        "charge_match_rate": (
            float(non_nan_df["charge_match"].mean()) if len(non_nan_df) else float("nan")
        ),
        "charge_match_rate_charged_refs": (
            float(charged["charge_match"].mean()) if len(charged) else float("nan")
        ),
        "num_valid_samples_charged_refs": int(len(charged)),
    })
    return stats


def evaluate_single_reference(work_item):
    """Evaluate all generated samples for one reference."""
    (
        index,
        pipeline_kwargs,
        rowwise_path,
        global_path,
        metadata,
    ) = work_item
    try:
        pipeline = ConditionalEvalPipeline(**pipeline_kwargs)
        blocker = rdBase.BlockLogs()
        try:
            pipeline.evaluate(num_workers=1, num_processes=1, verbose=False, timeout_minutes=15)
        finally:
            del blocker

        series_global, df_rowwise = pipeline.to_pandas()
        df_rowwise = df_rowwise.assign(**metadata)
        global_results = series_global.to_dict()
        global_results.update(metadata)
        with rowwise_path.open("wb") as handle:
            pickle.dump(df_rowwise, handle)
        with global_path.open("wb") as handle:
            pickle.dump(global_results, handle)
        return index, len(df_rowwise), None
    except Exception as error:
        return (
            index,
            None,
            f"{type(error).__name__}: {error}\n{traceback.format_exc()}",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--add-atoms", type=int, default=0)
    parser.add_argument("--add-pharms", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument(
        "--model-type", default="max",
        help="load_model model_type when --checkpoint is not given (default: max)",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--no-charge-conditioning", action="store_true",
        help="Do not condition on the reference formal charge, and do not pass "
             "expected_charge to shepherd-score",
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="Use the Triton fast-inference kernels (shepherd.fast_inference; CUDA only)",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument("--eval-workers", type=int, default=20, help="Parallel workers for evaluation over each reference")
    parser.add_argument("--test-path", type=Path, default=TEST_PATH)
    parser.add_argument(
        "--indices", type=int, nargs="+",
        help="Reference indices to run (default: every reference in --test-path)",
    )
    parser.add_argument(
        "--only-charged", action="store_true",
        help="Restrict to references with a non-zero formal charge",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=True)

    protomer = parser.add_argument_group(
        "protomer evaluation (protomer_evals/, after combining results)"
    )
    protomer.add_argument(
        "--skip-protomer-evals", action="store_true",
        help="Do not run the charge / protomer evaluation",
    )
    protomer.add_argument(
        "--protomer-methods", nargs="+", choices=PROTOMER_METHODS,
        default=["molscrub", "dimorphite_corrected"],
        help="Protonation methods (default: molscrub dimorphite_corrected; chemaxon "
             "needs a license plus --cxcalc and --molconvert)",
    )
    protomer.add_argument("--ph", type=float, default=7.4)
    protomer.add_argument(
        "--protomer-workers", type=int,
        help="Workers for protomer enumeration (default: --eval-workers)",
    )
    protomer.add_argument("--cxcalc", help="ChemAxon cxcalc executable")
    protomer.add_argument("--molconvert", help="ChemAxon molconvert executable")
    protomer.add_argument("--chemaxon-license", help="ChemAxon license file")

    args = parser.parse_args()
    if (
        not args.skip_protomer_evals
        and "chemaxon" in args.protomer_methods
        and not (args.cxcalc and args.molconvert)
    ):
        parser.error("--protomer-methods chemaxon needs --cxcalc and --molconvert")
    if args.add_atoms < 0 or args.add_pharms < 0:
        parser.error("--add-atoms and --add-pharms must be non-negative")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    return args


def main() -> None:
    args = parse_args()

    print('Loading ZINC20 test references...')
    # Expects a [(molblock, charges), ...]
    with open(args.test_path, "rb") as f:
        test_molblock_charges = pickle.load(f)
    test_molblock_charges = {i: v for i, v in enumerate(test_molblock_charges)}

    selected = args.indices if args.indices is not None else list(test_molblock_charges)
    if len(selected) != len(set(selected)):
        raise ValueError("--indices must be unique")
    missing = [i for i in selected if i not in test_molblock_charges]
    if missing:
        raise ValueError(f"missing molblock/charges for indices {missing}")

    print('Extracting interaction profiles...')
    prepared = {}
    for index in selected:
        molblock, charges = test_molblock_charges[index]
        mol = Chem.MolFromMolBlock(molblock, removeHs=False)
        if mol is None:
            raise ValueError(f"reference {index} has an invalid molblock")
        charges = np.asarray(charges)
        if charges.shape != (mol.GetNumAtoms(),):
            raise ValueError(
                f"reference {index} has {len(charges)} charges for {mol.GetNumAtoms()} atoms"
            )
        reference_charge = int(Chem.GetFormalCharge(mol))
        if args.only_charged and reference_charge == 0:
            continue

        profile: InteractionProfile = extract_interaction_profile(
            mol,
            partial_charges=charges,
            xtb_optimize=False,
            condition_atom_inds=None,
        )
        if profile is None:
            raise RuntimeError(f"reference {index} interaction-profile extraction failed")

        prepared[index] = (charges, reference_charge, profile)

    if args.only_charged:
        selected = [index for index in selected if index in prepared]
        print(f"--only-charged: {len(selected)} charged references")
    if not selected:
        raise ValueError("no references selected")

    model = load_model(
        model_type=args.model_type,
        local_checkpoint_path=str(args.checkpoint) if args.checkpoint else None,
        device=args.device,
        fast_inference=args.fast,
    )
    supports_charge = is_charge_conditioned(model)
    use_charge = supports_charge and not args.no_charge_conditioning
    if not supports_charge and not args.no_charge_conditioning:
        print(
            "NOTE: this checkpoint is not charge-conditioned; generating without a target "
            "charge and without expected_charge in evaluation.",
            file=sys.stderr,
        )
    if use_charge:
        require_expected_charge_support()
    print(f"Charge conditioning: {'on (reference formal charge)' if use_charge else 'off'}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config["charge_conditioning"] = use_charge
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and not args.overwrite:
        previous = json.loads(config_path.read_text())
        for key in ("model_type", "checkpoint", "test_path", "charge_conditioning",
                    "batch_size", "add_atoms", "add_pharms", "fast"):
            if previous.get(key) != config[key]:
                raise ValueError(f"Cached samples use different {key}. Choose a fresh --output-dir or --overwrite.")
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n"
    )

    failed = {}
    evaluation_work = []
    pbar = tqdm(selected, total=len(selected), desc="Generating", disable=not args.verbose)
    for index in pbar:
        pbar.set_description(f"Generating reference {index:03d}")
        rowwise_path = args.output_dir / f"reference_{index:03d}_rowwise.pkl"
        global_path = args.output_dir / f"reference_{index:03d}_global.pkl"
        raw_samples = args.output_dir / f"checkpoints/reference_{index:03d}_samples.pkl"
        if (
            rowwise_path.exists()
            and global_path.exists()
            and raw_samples.exists()
            and not args.overwrite
        ):
            print(f"Skipping completed reference {index}")
            continue

        try:
            charges, reference_charge, profile = prepared[index]
            target_charge = reference_charge if use_charge else None

            # None asks Max to infer the reference charge. Opt-out explicitly requests zero.
            generation_charge = (reference_charge if use_charge else 0) if supports_charge else None
            if raw_samples.exists() and not args.overwrite:
                with raw_samples.open("rb") as handle:
                    generated_samples: list[GeneratedSample] = pickle.load(handle)
            else:
                generated_samples = model.generate(
                    batch_size=args.batch_size,
                    N_x1=profile.n_atoms + args.add_atoms,
                    N_x4=profile.n_pharms + args.add_pharms,
                    condition=profile,
                    condition_modalities="all",
                    charge=generation_charge,
                    verbose=False,
                )
                with raw_samples.open("wb") as handle:
                    pickle.dump(generated_samples, handle)

            # Convert the generated samples to shepherd-score inputs.
            pipeline_kwargs = model.to_shepherd_score_inputs(
                generated_samples,
                condition=profile,
                condition_modalities="all",
                partial_charges=charges,
            )
            if target_charge is not None:
                # Try the conditioned charge first when rebuilding generated molecules
                pipeline_kwargs["expected_charge"] = int(target_charge)

            evaluation_work.append(
                (
                    index, pipeline_kwargs, rowwise_path, global_path,
                    {
                        "reference_index": index,
                        "mode": MODE,
                        "add_atoms": args.add_atoms,
                        "add_pharms": args.add_pharms,
                        "ref_charge": reference_charge,
                        "target_charge": target_charge,
                    },
                )
            )

        except Exception as error:
            failed[index] = f"{type(error).__name__}: {error}\n{traceback.format_exc()}"
            print(f"Reference {index} failed: {error}", file=sys.stderr)

        finally:
            if failed:
                (args.output_dir / "failed_references.json").write_text(
                    json.dumps({str(key): value for key, value in failed.items()}, indent=2)
                    + "\n"
                )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print('Starting evaluation...')
    if evaluation_work:
        worker_count = min(args.eval_workers, len(evaluation_work))
        spawn_context = mp.get_context("spawn")
        with spawn_context.Pool(worker_count) as pool:
            results = pool.imap_unordered(
                evaluate_single_reference,
                evaluation_work,
                chunksize=1,
            )
            for index, num_samples, error_message in tqdm(
                results,
                total=len(evaluation_work),
                desc="Evaluating references",
                disable=not args.verbose,
            ):
                if error_message is not None:
                    failed[index] = error_message
                    print(
                        f"Reference {index} failed: {error_message.splitlines()[0]}",
                        file=sys.stderr,
                    )
                if failed:
                    (args.output_dir / "failed_references.json").write_text(
                        json.dumps(
                            {str(key): value for key, value in failed.items()},
                            indent=2,
                        )
                        + "\n"
                    )

    print('Combining results...')
    frames = []
    del_paths = []
    for index in selected:
        path = args.output_dir / f"reference_{index:03d}_rowwise.pkl"
        if path.exists():
            with path.open("rb") as handle:
                frames.append(pickle.load(handle))
            del_paths.append(path)
        path = args.output_dir / f"reference_{index:03d}_global.pkl"
        if path.exists():
            del_paths.append(path)

    if not frames:
        raise RuntimeError("No references were evaluated. See failed_references.json for details.")
    combined = pd.concat(frames, ignore_index=True)
    combined = add_charge_columns(combined)
    combined_path = args.output_dir / "combined_results.pkl"
    with combined_path.open("wb") as handle:
        pickle.dump(combined, handle)

    stats = calculate_summary_statistics(combined)
    stats_path = args.output_dir / "combined_results_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")

    for path in del_paths:
        path.unlink()

    print(f"Saved combined results to {combined_path}")
    print(f"Saved summary statistics to {stats_path}")
    print(f"  Total samples: {stats['total_samples']}")
    print(f"  Validity rate (post-opt): {stats['validity_rate']:.3%}")
    print(f"  Charge match rate (valid samples): {stats['charge_match_rate']:.3%}")

    if not args.skip_protomer_evals and not combined.empty:
        print("Running charge / protomer evaluation...")
        protomer_argv = [
            "--output-dir", str(args.output_dir),
            "--rowwise", str(combined_path),
            "--methods", *args.protomer_methods,
            "--ph", str(args.ph),
            "--num-workers", str(args.protomer_workers or args.eval_workers),
        ]
        for flag, value in (
            ("--cxcalc", args.cxcalc),
            ("--molconvert", args.molconvert),
            ("--chemaxon-license", args.chemaxon_license),
        ):
            if value:
                protomer_argv += [flag, value]
        if args.overwrite:
            protomer_argv.append("--overwrite")
        # Writes protomer_rowwise.pkl and protomer_summary.json to --output-dir
        run_protomer_evals(protomer_argv)
    print("Done!")

if __name__ == "__main__":
    main()
