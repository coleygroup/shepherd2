#!/usr/bin/env python
"""Time conditional generation on one MOSES-aq test reference.

Measures speed only, with no sample evaluation. One reference is replicated
``batch_size`` times in each ``generate`` call, so every model and every device
does the same work: the same (N_x1, N_x4) layout, step count and seeds. Run it
once per model or device and compare mol/s at each run's best batch size.

The timed region is the ``model.generate`` call alone, bracketed by device
syncs. Each batch size gets ``--warmup`` discarded calls and then ``--repeats``
timed calls, reseeded per call, and the median is reported. The ladder runs in
ascending order and stops at the first out-of-memory batch size, which is
recorded in the results.

    python examples/experiments/run_timing_benchmark.py --out out/timing/mosesaq.json
    python examples/experiments/run_timing_benchmark.py --model max --out out/timing/max.json
    python examples/experiments/run_timing_benchmark.py --fast --out out/timing/mosesaq_fast.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from shepherd import load_model
from shepherd.inference.utils import resolve_early_stop_steps
from shepherd.interaction_profile import extract_interaction_profile

ROOT = Path(__file__).resolve().parents[2]
TEST_PATH = ROOT / "data" / "conformers" / "moses_aq" / "moses_test_scaffold_molblock_charges.pkl"
DEFAULT_LADDER = [24, 48, 96, 192, 384, 768, 1024, 2048]


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def synchronize(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    elif device == "mps":
        torch.mps.empty_cache()


def peak_memory_gb(device: str) -> float | None:
    if device.startswith("cuda"):
        return round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    return None


def is_oom(error: BaseException) -> bool:
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def load_reference(test_path: Path, index: int):
    """Interaction profile of one reference (molblock, partial charges) pair."""
    with test_path.open("rb") as handle:
        molblock, charges = pickle.load(handle)[index]
    mol = Chem.MolFromMolBlock(molblock, removeHs=False)
    if mol is None:
        raise ValueError(f"reference {index} has an invalid molblock")
    profile = extract_interaction_profile(
        mol, partial_charges=np.asarray(charges), xtb_optimize=False
    )
    if profile is None:
        raise RuntimeError(f"reference {index}: interaction-profile extraction failed")
    return profile


def timed_generate(model, device, profile, batch_size, seed, num_steps, early_stop) -> float:
    """Wall-clock seconds of one generate call, seeded just before it."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    synchronize(device)
    start = time.perf_counter()
    model.generate(
        batch_size=batch_size,
        N_x1=int(profile.n_atoms),
        N_x4=int(profile.n_pharms),
        condition=profile,
        condition_modalities="all",
        num_steps=num_steps,
        early_stop_edm=early_stop,
        verbose=False,
    )
    synchronize(device)
    return time.perf_counter() - start


def environment_info(device: str) -> dict:
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "device": device}
    if device.startswith("cuda"):
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        info.update(
            gpu=properties.name,
            gpu_memory_gb=round(properties.total_memory / 1024**3, 2),
            cuda=torch.version.cuda,
        )
    return info


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="mosesaq", help="Model type passed to load_model (e.g. mosesaq, max)")
    parser.add_argument("--checkpoint", type=Path, help="Local checkpoint instead of the Hugging Face download")
    parser.add_argument("--fast", action="store_true", help="Use the Triton fast-inference kernels")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--matmul-precision", default="high", choices=["highest", "high", "medium"])
    parser.add_argument("--test-path", type=Path, default=TEST_PATH, help="(molblock, charges) references pickle")
    parser.add_argument("--index", type=int, default=27, help="Reference index (default 27: N_x1=50, N_x4=8)")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=DEFAULT_LADDER)
    parser.add_argument("--num-steps", type=int, default=400)
    parser.add_argument("--early-stop", type=float, default=0.9)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--label", help="Name for this run (default: <model>_<fast|base>)")
    parser.add_argument("--out", type=Path, required=True, help="Results JSON")
    args = parser.parse_args()

    torch.set_float32_matmul_precision(args.matmul_precision)
    label = args.label or f"{args.model}_{'fast' if args.fast else 'base'}"

    profile = load_reference(args.test_path, args.index)
    n_x1, n_x4 = int(profile.n_atoms), int(profile.n_pharms)
    print(f"[{label}] reference {args.index}: N_x1={n_x1}, N_x4={n_x4}, device {args.device}")

    model = load_model(
        model_type=args.model,
        local_checkpoint_path=str(args.checkpoint) if args.checkpoint else None,
        device=args.device,
        fast_inference=args.fast,
    )
    steps_run = resolve_early_stop_steps(args.early_stop, args.num_steps)

    results = []
    payload = {
        "label": label,
        "reference_index": args.index,
        "n_x1": n_x1,
        "n_x4": n_x4,
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "steps_run": steps_run,
        "environment": environment_info(args.device),
        "results": results,
    }

    def write() -> None:
        # Rewritten after every batch size, so an interrupted run keeps what it finished.
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n")

    def call(batch_size: int, seed: int) -> float:
        return timed_generate(model, args.device, profile, batch_size, seed, args.num_steps, args.early_stop)

    for batch_size in sorted(args.batch_sizes):
        reset_peak_memory(args.device)
        record = {"batch_size": batch_size}
        try:
            warmup = [call(batch_size, args.seed - 1) for _ in range(args.warmup)]
            seconds = [call(batch_size, args.seed + r) for r in range(args.repeats)]
        except Exception as error:
            if not is_oom(error):
                raise
            record.update(ok=False, error="out of memory")
            results.append(record)
            write()
            print(f"[{label}] B={batch_size}: out of memory, stopping")
            break

        median = statistics.median(seconds)
        record.update(
            ok=True,
            warmup_seconds=warmup,
            seconds=seconds,
            median_seconds=median,
            mol_per_s=batch_size / median,
            ms_per_mol=1000.0 * median / batch_size,
            peak_memory_gb=peak_memory_gb(args.device),
        )
        results.append(record)
        write()
        memory = f", peak {record['peak_memory_gb']:.1f} GB" if record["peak_memory_gb"] is not None else ""
        print(
            f"[{label}] B={batch_size}: {median:.2f} s/batch, {record['mol_per_s']:.2f} mol/s, "
            f"{record['ms_per_mol']:.1f} ms/mol{memory}"
        )

    finished = [r for r in results if r["ok"]]
    if finished:
        best = max(finished, key=lambda r: r["mol_per_s"])
        payload["best"] = {"batch_size": best["batch_size"], "mol_per_s": best["mol_per_s"]}
        print(f"[{label}] best: {best['mol_per_s']:.2f} mol/s at B={best['batch_size']}")
    write()
    print(f"[{label}] wrote {args.out}")


if __name__ == "__main__":
    main()
