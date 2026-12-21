"""Scaffold atoms the checkpoint's x1 vocabulary cannot type are dropped.

ShEPhERD-2 Max (ZINC20) carries no I, P or Si, so a scaffold selection made against
a MOSES-aq reference can name an atom Max has no type for. These cover the shared
helpers in ``shepherd.utils.generation`` that both ``generate.py`` and
``examples/experiments/run_molgenbench_generate.py`` use to drop such atoms.
"""

from types import SimpleNamespace

import pytest
from rdkit import Chem

from shepherd.interaction_profile import InteractionProfile
from shepherd.utils.generation import (
    Conditioning,
    drop_unsupported_scaffold_atoms,
    partition_scaffold_indices,
    supported_atom_symbols,
)

# MOSES-aq supports I/P/S/Si; ZINC20 (Max) does not carry I, P or Si.
MOSESAQ_ATOM_TYPES = ["Dummy", "C", "N", "O", "F", "S", "Cl", "Br", "I", "P", "Si"]
MAX_ATOM_TYPES = ["Dummy", "C", "N", "O", "F", "S", "Cl", "Br"]


def _model(atom_types):
    return SimpleNamespace(params={"dataset": {"x1": {"atom_types": atom_types}}})


def _mol(smiles):
    """A molecule with a conformer, so ``with_condition_atoms`` can read positions."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    from rdkit.Chem import AllChem

    assert AllChem.EmbedMolecule(mol, randomSeed=0xF00D) == 0
    return mol


def _conditioning(mol, scaffold_inds, ref_index=0):
    profile = InteractionProfile(mol=mol).with_condition_atoms(scaffold_inds)
    return Conditioning(profile=profile, scaffold=True, ref_index=ref_index)


# --- supported_atom_symbols ---------------------------------------------------


def test_supported_atom_symbols_drops_the_dummy_type():
    assert supported_atom_symbols(_model(MAX_ATOM_TYPES)) == {
        "C", "N", "O", "F", "S", "Cl", "Br",
    }


def test_supported_atom_symbols_ignores_non_string_vocabulary_entries():
    """Some checkpoints store atomic numbers alongside symbols; only symbols count."""
    model = _model(["Dummy", "C", 6, "N", 7, None])
    assert supported_atom_symbols(model) == {"C", "N"}


def test_max_vocabulary_is_a_subset_of_mosesaq():
    max_symbols = supported_atom_symbols(_model(MAX_ATOM_TYPES))
    mosesaq_symbols = supported_atom_symbols(_model(MOSESAQ_ATOM_TYPES))
    assert max_symbols < mosesaq_symbols
    assert {"I", "P", "Si"} <= mosesaq_symbols - max_symbols


# --- partition_scaffold_indices -----------------------------------------------


def test_partition_keeps_every_index_when_all_are_supported():
    mol = _mol("c1ccccc1O")
    kept, dropped = partition_scaffold_indices(mol, [0, 1, 2], {"C", "O"})
    assert kept == [0, 1, 2]
    assert dropped == []


def test_partition_reports_dropped_atoms_with_their_element():
    # Iodobenzene: atom 0 is I, the rest are aromatic carbons.
    mol = _mol("Ic1ccccc1")
    assert mol.GetAtomWithIdx(0).GetSymbol() == "I"
    kept, dropped = partition_scaffold_indices(mol, [0, 1, 2], {"C"})
    assert kept == [1, 2]
    assert dropped == [(0, "I")]


def test_partition_preserves_the_given_order_and_duplicates():
    mol = _mol("Ic1ccccc1")
    kept, dropped = partition_scaffold_indices(mol, [3, 1, 3, 0], {"C"})
    assert kept == [3, 1, 3]
    assert dropped == [(0, "I")]


def test_partition_accepts_numpy_style_integer_indices():
    """``condition_atoms.inds`` may hold numpy ints; the helper returns plain ints."""
    np = pytest.importorskip("numpy")
    mol = _mol("Ic1ccccc1")
    kept, dropped = partition_scaffold_indices(
        mol, np.array([0, 1, 2]), {"C"}
    )
    assert kept == [1, 2] and all(type(i) is int for i in kept)
    assert dropped == [(0, "I")] and type(dropped[0][0]) is int


def test_partition_drops_everything_when_nothing_is_supported():
    mol = _mol("c1ccccc1O")
    kept, dropped = partition_scaffold_indices(mol, [0, 1], set())
    assert kept == []
    assert [index for index, _ in dropped] == [0, 1]


# --- drop_unsupported_scaffold_atoms ------------------------------------------


def test_scaffold_is_untouched_when_the_model_types_every_atom():
    mol = _mol("Ic1ccccc1")
    cond = _conditioning(mol, [0, 1, 2])
    before = list(cond.profile.condition_atoms.inds)

    drop_unsupported_scaffold_atoms([cond], _model(MOSESAQ_ATOM_TYPES), "mosesaq")

    assert list(cond.profile.condition_atoms.inds) == before
    assert cond.scaffold is True


def test_unsupported_atoms_are_dropped_but_the_scaffold_survives(capsys):
    mol = _mol("Ic1ccccc1")
    cond = _conditioning(mol, [0, 1, 2], ref_index=7)

    drop_unsupported_scaffold_atoms([cond], _model(MAX_ATOM_TYPES), "max")

    assert list(cond.profile.condition_atoms.inds) == [1, 2]
    assert cond.scaffold is True
    out = capsys.readouterr().out
    assert "reference 7" in out and "0 (I)" in out and "max" in out


def test_the_dropped_atom_leaves_behind_no_type_or_position():
    """A dropped atom must not survive as a type/position pair in condition_atoms."""
    mol = _mol("Ic1ccccc1")
    cond = _conditioning(mol, [0, 1, 2])

    drop_unsupported_scaffold_atoms([cond], _model(MAX_ATOM_TYPES), "max")

    atoms = cond.profile.condition_atoms
    assert len(atoms.inds) == 2
    for field in ("types", "pos", "formal_charges"):
        value = getattr(atoms, field, None)
        if value is not None:
            assert len(value) == 2, f"{field} still carries the dropped atom"
    iodine_number = Chem.Atom("I").GetAtomicNum()
    assert iodine_number not in list(atoms.types or [])


def test_losing_every_atom_falls_back_to_plain_interaction_conditioning(capsys):
    # Tetraiodomethane: every heavy scaffold atom but the carbon is iodine.
    mol = _mol("IC(I)(I)I")
    iodines = [
        atom.GetIdx() for atom in mol.GetAtoms() if atom.GetSymbol() == "I"
    ]
    cond = _conditioning(mol, iodines, ref_index=3)

    drop_unsupported_scaffold_atoms([cond], _model(MAX_ATOM_TYPES), "max")

    assert cond.profile.condition_atoms is None
    assert cond.scaffold is False
    assert "no scaffold atoms left" in capsys.readouterr().out


def test_references_without_scaffold_conditioning_are_skipped():
    mol = _mol("Ic1ccccc1")
    profile = InteractionProfile(mol=mol).with_condition_atoms([0, 1])
    # scaffold=False means the atoms are not being fixed, so they need no typing.
    cond = Conditioning(profile=profile, scaffold=False, ref_index=0)

    drop_unsupported_scaffold_atoms([cond], _model(MAX_ATOM_TYPES), "max")

    assert list(cond.profile.condition_atoms.inds) == [0, 1]


def test_a_profile_without_condition_atoms_is_left_alone():
    cond = Conditioning(
        profile=InteractionProfile(mol=_mol("Ic1ccccc1")),
        scaffold=True,
        ref_index=0,
    )

    drop_unsupported_scaffold_atoms([cond], _model(MAX_ATOM_TYPES), "max")

    assert cond.profile.condition_atoms is None


def test_the_record_keeps_the_scaffold_as_the_user_asked_for_it():
    """Resuming is judged on the requested selection, not the filtered one."""
    mol = _mol("Ic1ccccc1")
    cond = _conditioning(mol, [0, 1, 2])
    cond.record["scaffold_atoms"] = [0, 1, 2]

    drop_unsupported_scaffold_atoms([cond], _model(MAX_ATOM_TYPES), "max")

    assert cond.record["scaffold_atoms"] == [0, 1, 2]
    assert list(cond.profile.condition_atoms.inds) == [1, 2]


def test_each_reference_is_filtered_independently():
    supported_only = _conditioning(_mol("c1ccccc1O"), [0, 1], ref_index=0)
    mixed = _conditioning(_mol("Ic1ccccc1"), [0, 1, 2], ref_index=1)

    drop_unsupported_scaffold_atoms(
        [supported_only, mixed], _model(MAX_ATOM_TYPES), "max"
    )

    assert list(supported_only.profile.condition_atoms.inds) == [0, 1]
    assert list(mixed.profile.condition_atoms.inds) == [1, 2]
    assert supported_only.scaffold is True and mixed.scaffold is True
