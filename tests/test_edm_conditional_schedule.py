from types import SimpleNamespace

import numpy as np
import pytest
import torch

from shepherd.inference.edm_sampler import get_edm_sigma_schedule
from shepherd.inference.sampler import generate
from shepherd.interaction_profile import InteractionProfile


class _RecordingModel:
    def __init__(self):
        self.recorded_sigmas: list[float] = []

    def forward(self, input_dict: dict):
        sigma_val = float(input_dict['x1']['decoder']['sigma'][0].item())
        self.recorded_sigmas.append(sigma_val)

        x1_dec = input_dict['x1']['decoder']
        x2_dec = input_dict['x2']['decoder']
        x3_dec = input_dict['x3']['decoder']
        x4_dec = input_dict['x4']['decoder']

        output_dict = {
            'x1': {
                'decoder': {
                    'denoiser': {
                        'pos_out': torch.zeros_like(x1_dec['pos']),
                        'x_out': torch.zeros_like(x1_dec['x']),
                        'bond_edge_x_out': torch.zeros_like(x1_dec['bond_edge_x']),
                    }
                }
            },
            'x2': {
                'decoder': {
                    'denoiser': {
                        'pos_out': torch.zeros_like(x2_dec['pos']),
                    }
                }
            },
            'x3': {
                'decoder': {
                    'denoiser': {
                        'pos_out': torch.zeros_like(x3_dec['pos']),
                        'x_out': torch.zeros_like(x3_dec['x']),
                    }
                }
            },
            'x4': {
                'decoder': {
                    'denoiser': {
                        'pos_out': torch.zeros_like(x4_dec['pos']),
                        'direction_out': torch.zeros_like(x4_dec['direction']),
                        'x_out': torch.zeros_like(x4_dec['x']),
                    }
                }
            },
        }
        return None, output_dict


def _make_dummy_model_pl(edm_params: dict):
    params = {
        'edm': dict(edm_params),
        'scaffold_conditioning': True,
        'dataset': {
            'scale_point_cloud': 1.0,
            'x1': {
                'atom_types': [None, 'H', 'C', 'N', 'O'],
                'charge_types': [0, 1, -1],
                'bond_types': [None, 'SINGLE', 'DOUBLE'],
                'scale_atom_features': 0.25,
                'scale_bond_features': 1.0,
            },
            'x2': {'num_points': 4},
            'x3': {'num_points': 4, 'scale_node_features': 1.0},
            'x4': {
                'max_node_types': 5,
                'scale_node_features': 1.0,
                'scale_vector_features': 1.0,
            },
        },
    }
    return SimpleNamespace(
        params=params,
        device=torch.device('cpu'),
        model=_RecordingModel(),
    )


def _make_dummy_profile() -> InteractionProfile:
    return InteractionProfile(
        surface=np.zeros((4, 3), dtype=np.float32),
        electrostatics=np.zeros(4, dtype=np.float32),
        pharm_types=np.array([0, 1], dtype=int),
        pharm_positions=np.zeros((2, 3), dtype=np.float32),
        pharm_directions=np.zeros((2, 3), dtype=np.float32),
        n_atoms=3,
    )


def test_conditional_generate_uses_sigma_schedule_overrides():
    # Matches training/parameters/base.yaml where checkpoint stores sigma_max=2.0
    checkpoint_edm = {
        'sigma_data_pos': 3.0,
        'sigma_max': 2.0,
        'sigma_min': 1e-3,
        'rho': 7.0,
    }
    model_pl = _make_dummy_model_pl(checkpoint_edm)
    profile = _make_dummy_profile()

    generate(
        model_pl,
        batch_size=1,
        N_x1=3,
        N_x4=2,
        condition=profile,
        num_steps=5,
        early_stop_edm=-1,
        sigma_max=5.0,
        sigma_min=0.05,
        rho=3.0,
        verbose=False,
    )

    expected = get_edm_sigma_schedule(
        5, {'sigma_data_pos': 3.0, 'sigma_max': 5.0, 'sigma_min': 0.05, 'rho': 3.0}
    )[:-1]
    np.testing.assert_allclose(model_pl.model.recorded_sigmas, expected, rtol=1e-6)
    # Caller overrides must not mutate model_pl.params['edm']
    assert model_pl.params['edm'] == checkpoint_edm


def test_conditional_generate_default_sigma_max_overrides_checkpoint_param():
    # generate() defaults to sigma_max=3.0 while base.yaml sets sigma_max=2.0
    model_pl = _make_dummy_model_pl({'sigma_data_pos': 3.0, 'sigma_max': 2.0})
    profile = _make_dummy_profile()

    generate(
        model_pl,
        batch_size=1,
        N_x1=3,
        N_x4=2,
        condition=profile,
        num_steps=4,
        early_stop_edm=-1,
        verbose=False,
    )

    expected = get_edm_sigma_schedule(
        4, {'sigma_data_pos': 3.0, 'sigma_max': 3.0, 'sigma_min': 0.001, 'rho': 7.0}
    )[:-1]
    np.testing.assert_allclose(model_pl.model.recorded_sigmas, expected, rtol=1e-6)


def test_conditional_generate_none_overrides_fall_back_to_model_params():
    checkpoint_edm = {
        'sigma_data_pos': 3.0,
        'sigma_max': 2.0,
        'sigma_min': 0.02,
        'rho': 5.0,
    }
    model_pl = _make_dummy_model_pl(checkpoint_edm)
    profile = _make_dummy_profile()

    generate(
        model_pl,
        batch_size=1,
        N_x1=3,
        N_x4=2,
        condition=profile,
        num_steps=4,
        early_stop_edm=-1,
        sigma_max=None,
        sigma_min=None,
        rho=None,
        verbose=False,
    )

    expected = get_edm_sigma_schedule(4, checkpoint_edm)[:-1]
    np.testing.assert_allclose(model_pl.model.recorded_sigmas, expected, rtol=1e-6)


@pytest.mark.parametrize("charge,expected", [
    (None, [-1, -1]), (0, [0, 0]), (1, [1, 1]), ([-2, 1], [-2, 1]),
])
def test_max_charge_and_schedule_reach_model(charge, expected):
    from unittest.mock import Mock
    from rdkit import Chem
    from shepherd import ShepherdModel

    pl = _make_dummy_model_pl({"sigma_max": 2.0})
    pl.params["charge_conditioning"] = {"enabled": True}
    pl.freeze = pl.unfreeze = Mock()
    pl.model.forward = Mock(wraps=pl.model.forward)
    profile = _make_dummy_profile()
    profile.mol = Chem.MolFromSmiles("[Cl-]")
    ShepherdModel(pl).generate(2, 3, 2, profile, num_steps=3, early_stop_edm=-1,
                               charge=charge, sigma_max=5, sigma_min=.02, rho=4, verbose=False)
    for call in pl.model.forward.call_args_list:
        assert call.args[0]["x1"]["decoder"]["net_charge"].tolist() == expected
    np.testing.assert_allclose(pl.model.recorded_sigmas, get_edm_sigma_schedule(
        3, {"sigma_max": 5, "sigma_min": .02, "rho": 4})[:-1], rtol=1e-6)
    assert pl.params["edm"] == {"sigma_max": 2.0}


def test_legacy_positional_generation():
    from unittest.mock import Mock
    from shepherd import ShepherdModel

    pl = _make_dummy_model_pl({})
    pl.freeze = pl.unfreeze = Mock()
    pl.model.forward = Mock(wraps=pl.model.forward)
    # num_steps and early_stop_edm were positional before charge was introduced.
    ShepherdModel(pl).generate(1, 3, 2, None, "all", "origin", None, False, False, None,
                               3, -1, verbose=False)
    assert len(pl.model.recorded_sigmas) == 3
    assert pl.model.forward.call_args.args[0]["x1"]["decoder"]["net_charge"].tolist() == [0]


@pytest.mark.parametrize("composition", [True, False])
def test_distributed_charge_order(monkeypatch, composition):
    from shepherd import ShepherdModel
    from shepherd.utils import distributed_generation as dg

    model = ShepherdModel(_make_dummy_model_pl({}), checkpoint_path="weights.ckpt")
    def capture(pl, method, generate_kwargs, **options):
        assert method == ("generate_composition" if composition else "generate")
        return dg.shard_generate_kwargs(generate_kwargs, 2)
    monkeypatch.setattr(dg, "run_distributed", capture)
    kwargs = dict(batch_size=3, N_x1=3, N_x4=2, charge=[1, 0, -1], sigma_min=.03)
    if composition:
        shards = model.generate_composition_distributed(**kwargs, profiles=[_make_dummy_profile()],
                                                       weights_conditions=np.ones(1))
    else:
        shards = model.generate_distributed(**kwargs)
    assert [(start, local["charge"]) for start, local in shards] == [(0, [1, 0]), (2, [-1])]
    assert all(local["sigma_min"] == .03 for _, local in shards)


def test_composition_scaffold_priority_profile_and_charge(monkeypatch):
    from shepherd.comp_inference import sampler
    from unittest.mock import Mock
    from shepherd import ShepherdModel
    from shepherd.interaction_profile import ConditionAtoms

    pl = _make_dummy_model_pl({})
    pl.params["charge_conditioning"] = {"enabled": True}
    pl.freeze = pl.unfreeze = Mock()
    pl.model.forward = Mock(wraps=pl.model.forward)
    profile = _make_dummy_profile().subselection_pharm(pharm_prioritization_labels=[0, 1])
    inpaint = Mock(wraps=sampler.gen_edm_inpainting_dict)
    monkeypatch.setattr(sampler, "gen_edm_inpainting_dict", inpaint)
    atoms = ConditionAtoms(inds=[0], types=[6], pos=np.zeros((1, 3)), formal_charges=np.array([0]))
    ShepherdModel(pl).generate_composition(3, 2, 2, profiles=[profile], weights_conditions=np.array([.5]),
        atom_condition=atoms, scaffold_conditioning=True, pharmacophore_conditioning=True,
        charge=[-1, 1], sigma_max=4, num_steps=3, early_stop_edm=1, verbose=False)
    batch = pl.model.forward.call_args.args[0]
    decoder = batch["x1"]["decoder"]
    # Composition stacks the unconditional batch and the profile-conditioned batch.
    assert decoder["net_charge"].tolist() == [-1, 1, -1, 1]
    assert decoder["scaffold_task"].all()
    assert inpaint.call_args.kwargs["pharmacophore_conditioning"] is True
    assert inpaint.call_args.kwargs["pharm_types"].tolist() == [1]
    assert pl.params["scaffold_conditioning"]
    assert pl.model.recorded_sigmas == pytest.approx([4])
