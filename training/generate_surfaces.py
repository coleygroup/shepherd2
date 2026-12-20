"""Precompute one surface per molecule for HeteroDatasetHDF5.

Run once per input file, keeping the cache separate from the training data:
    python training/generate_surfaces.py --src data/molblock_charges_0.h5 --out cache/surfaces_0.h5
"""

import argparse
from pathlib import Path
import zlib

import h5py
import numpy as np
import open3d as o3d
from rdkit import Chem
from shepherd_score.generate_point_cloud import get_atomic_vdw_radii, get_molecular_surface
from tqdm import tqdm


NUM_POINTS = 75
PROBE_RADIUS = 0.6
NUM_SAMPLES_PER_ATOM = 20


def generate_surfaces(
    src: Path, out: Path, num_points: int = NUM_POINTS, probe_radius: float = PROBE_RADIUS
):
    """Store float16 surface points relative to each molecule's atom centroid."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(src, "r") as source, h5py.File(out, "w") as cache:
        molblocks = source["molblocks"]
        n = len(molblocks)
        cache.attrs.update(
            source_file=src.name,
            source_n_molecules=n,
            num_points=num_points,
            probe_radius=probe_radius,
            num_samples_per_atom=NUM_SAMPLES_PER_ATOM,
            centering="atom_centroid",
            complete=0,
        )
        # The loader indexes surfaces by molecule and draw.
        surfaces = cache.create_dataset("surface", (n, 1, num_points, 3), dtype=np.float16)
        n_atoms = cache.create_dataset("n_atoms", (n,), dtype=np.int16)
        checksums = cache.create_dataset("mb_crc32", (n,), dtype=np.uint32)

        for i, block in enumerate(tqdm(molblocks, desc=src.name)):
            mol = Chem.MolFromMolBlock(block.decode("utf-8"), removeHs=False)
            coords = mol.GetConformer().GetPositions()

            # Open3D samples the mesh using its own global random number generator.
            o3d.utility.random.seed(zlib.crc32(f"{src.name}:{i}".encode()) & 0x7FFFFFFF)
            points = get_molecular_surface(
                coords,
                get_atomic_vdw_radii(mol),
                num_points=num_points,
                probe_radius=probe_radius,
                num_samples_per_atom=NUM_SAMPLES_PER_ATOM,
            )
            surfaces[i, 0] = (points - coords.mean(0)).astype(np.float16)
            n_atoms[i] = mol.GetNumAtoms()
            checksums[i] = zlib.crc32(block)

        cache.attrs["complete"] = 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-points", type=int, default=NUM_POINTS)
    parser.add_argument("--probe-radius", type=float, default=PROBE_RADIUS)
    generate_surfaces(**vars(parser.parse_args()))
