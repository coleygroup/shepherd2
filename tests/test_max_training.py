import zlib

import h5py
import numpy as np
from rdkit import Chem
import torch

from shepherd import datasets
from shepherd.data_utils.hdf5_dataset import HeteroDatasetHDF5


def test_cached_and_uncached_surfaces(tmp_path, monkeypatch):
    data, cache = tmp_path / "data", tmp_path / "cache"
    data.mkdir()
    cache.mkdir()
    block = Chem.MolToMolBlock(Chem.MolFromSmiles("CO"))
    source = data / "molblock_charges_0.h5"
    with h5py.File(source, "w") as f:
        f.attrs["n_molecules"] = 1
        f["molblocks"] = [block.encode()]
        f["charges_lengths"] = [2]
        f["charges"] = [[.2, -.2]]
    points = np.array([[1., 1., 1.], [-1., 2., 3.], [1., 0., 2.]])
    with h5py.File(cache / "surfaces_0.h5", "w") as f:
        f.attrs.update(complete=1, source_file=source.name, source_n_molecules=1, num_points=3,
                       probe_radius=.6, num_samples_per_atom=20, centering="atom_centroid")
        f["surface"] = points[None, None]
        f["n_atoms"] = [2]
        f["mb_crc32"] = [zlib.crc32(block.encode())]
    calls = []
    def surface(centers, radii, **kwargs):
        calls.append(centers)
        return points + centers.mean(0)
    monkeypatch.setitem(datasets._get_shepherd_utils(), "get_molecular_surface", surface)
    kwargs = dict(x1=True, x2=False, x3=True, x4=False, num_points_x3=3, scale_point_cloud=1.5)
    graphs = []
    for directory in [None, cache]:
        np.random.seed(16)
        torch.manual_seed(16)
        graphs.append(HeteroDatasetHDF5(data, surface_cache_dir=directory, **kwargs)[0])
    assert len(calls) == 1
    for key in ("pos", "pos_forward_noised", "x", "x_forward_noised", "virtual_node_mask"):
        torch.testing.assert_close(graphs[0]["x3"][key], graphs[1]["x3"][key])


def test_generate_surfaces(tmp_path):
    import open3d as o3d
    from training.generate_surfaces import generate_surfaces

    data = tmp_path / "data"
    data.mkdir()
    source = data / "molblock_charges_0.h5"
    # A nonzero centroid exercises the translation between the file and training frames.
    mol = Chem.MolFromSmiles("CCO")
    conf = Chem.Conformer(3)
    for i, pos in enumerate([(9., 4., 0.), (10.5, 4., 0.), (11., 5.3, 0.)]):
        conf.SetAtomPosition(i, pos)
    mol.AddConformer(conf)
    block = Chem.MolToMolBlock(mol)
    with h5py.File(source, "w") as f:
        f.attrs["n_molecules"] = 2
        f["molblocks"] = [block.encode()] * 2
        f["charges_lengths"] = [3, 3]
        f["charges"] = [[.1, .1, -.2]] * 2

    cache = tmp_path / "cache"
    generate_surfaces(source, cache / "surfaces_0.h5")
    kwargs = dict(x1=True, x2=False, x3=True, x4=False, num_points_x3=75, probe_radius=.6)
    cached = HeteroDatasetHDF5(data, surface_cache_dir=cache, **kwargs)
    uncached = HeteroDatasetHDF5(data, **kwargs)
    for i in range(2):
        o3d.utility.random.seed(zlib.crc32(f"{source.name}:{i}".encode()) & 0x7FFFFFFF)
        np.random.seed(16)
        torch.manual_seed(16)
        expected = uncached[i]["x3"]["pos"]
        np.random.seed(16)
        torch.manual_seed(16)
        actual = cached[i]["x3"]["pos"]
        torch.testing.assert_close(actual, expected, atol=.004, rtol=0)
