import unittest
from pathlib import Path

import numpy as np
import torch

from macro.canonical_eval import EvalArgs, apply_config_overrides, load_yaml, move_obs_to_device
from macro.net_env.cpn_env import CPNEnv
from macro.tools.policy.risk_shield import (
    candidate_feature,
    candidate_features,
    load_risk_model,
    model_uses_context,
    model_uses_policy_context,
    risk_score_for_candidate,
    risk_scores,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class SumRiskModel(torch.nn.Module):
    def forward(self, x):
        return x.sum(dim=1)


class FakeTask:
    path = [0, 1]


class FakeEnv:
    node_num = 4
    node_degrees = np.asarray([2.0, 3.0, 1.0, 4.0], dtype=np.float32)
    link_capacity = np.asarray(
        [
            [0.0, 1000.0, 500.0, 0.0],
            [1000.0, 0.0, 250.0, 1500.0],
            [500.0, 250.0, 0.0, 0.0],
            [0.0, 1500.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    is_compute_node = np.asarray([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    current_task = FakeTask()
    current_max_hops_per_task = 6
    max_hops = 6


def make_obs():
    return {
        'candidate_nodes': torch.tensor([1, 2, 3], dtype=torch.long),
        'current_node': torch.tensor([0], dtype=torch.long),
        'candidate_edge_feat': torch.tensor(
            [
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
                [0.7, 0.8, 0.9],
            ],
            dtype=torch.float32,
        ),
        'task_feat': torch.tensor([0.2, 0.4], dtype=torch.float32),
        'node_feats': torch.tensor(
            [
                [0.1, 0.2],
                [0.3, 0.4],
                [0.5, 0.6],
                [0.7, 0.8],
            ],
            dtype=torch.float32,
        ),
        'legal_action_mask': torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
    }


class RiskShieldFastPathTest(unittest.TestCase):
    def test_selected_fast_score_matches_full_candidate_score(self):
        model = SumRiskModel()
        model.risk_feature_options = {
            'include_context': False,
            'include_policy_context': True,
        }
        obs = make_obs()

        selected_idx = 1
        full = risk_scores(model, obs, selected_idx=selected_idx)
        fast = risk_score_for_candidate(model, obs, selected_idx, selected=True)

        self.assertEqual(float(full[selected_idx]), float(fast))

    def test_vectorized_candidate_features_match_single_candidate_features(self):
        obs = make_obs()
        env = FakeEnv()
        selected_idx = 1

        matrix = candidate_features(
            obs,
            env=env,
            include_context=True,
            include_policy_context=True,
            selected_idx=selected_idx,
        )
        rows = torch.stack([
            candidate_feature(
                obs,
                idx,
                env=env,
                include_context=True,
                include_policy_context=True,
                selected=idx == selected_idx,
            )
            for idx in range(obs['candidate_nodes'].numel())
        ])

        self.assertTrue(torch.allclose(matrix, rows))

    def test_policy_nearmiss_model_matches_no_wait_feature_layout(self):
        risk_model, _threshold = load_risk_model(
            REPO_ROOT / 'shieldroute/model/risk_shield_policy_nearmiss_mixed_policy_context/risk_shield.pt'
        )
        expected_dim = int(risk_model.net[0].in_features)
        task_cfg = load_yaml('shieldroute/configs/cpn_task_trace_abilene_azure_ba1000_pressure.yaml')

        no_wait_train_cfg = apply_config_overrides(
            load_yaml('shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml'),
            ['compute_capacity_scale=0.4', 'link_capacity_scale=0.4'],
        )
        env = CPNEnv(
            EvalArgs('BA_CloudEdge_1000', 1, 'none', no_wait_train_cfg, None, True, 2),
            task_cfg,
            no_wait_train_cfg,
            None,
        )
        env.setup('BA_CloudEdge_1000')
        env.reset()
        obs = move_obs_to_device(env.reset_task(), torch.device('cpu'))
        no_wait_features = candidate_features(
            obs,
            env=env,
            include_context=model_uses_context(risk_model),
            include_policy_context=model_uses_policy_context(risk_model),
            selected_idx=0,
        )
        self.assertEqual(no_wait_features.size(1), expected_dim)

        fast_train_cfg = apply_config_overrides(
            load_yaml('shieldroute/configs/cpn_train_fast.yaml'),
            ['compute_capacity_scale=0.4', 'link_capacity_scale=0.4'],
        )
        fast_env = CPNEnv(
            EvalArgs('BA_CloudEdge_1000', 1, 'none', fast_train_cfg, None, True, 2),
            task_cfg,
            fast_train_cfg,
            None,
        )
        fast_env.setup('BA_CloudEdge_1000')
        fast_env.reset()
        fast_obs = move_obs_to_device(fast_env.reset_task(), torch.device('cpu'))
        fast_features = candidate_features(
            fast_obs,
            env=fast_env,
            include_context=model_uses_context(risk_model),
            include_policy_context=model_uses_policy_context(risk_model),
            selected_idx=0,
        )
        self.assertNotEqual(fast_features.size(1), expected_dim)


if __name__ == '__main__':
    unittest.main()
