import random
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch


@dataclass
class TrajectoryStep:
    obs: Dict
    action: int
    reward: float
    done: bool
    value: float
    log_prob: float
    task_id: int
    teacher_action: int = -1
    next_obs: Optional[Dict] = None


class SharedTrajectoryBuffer:
    def __init__(self, gamma=0.99, gae_lambda=0.95, use_gae=True):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.use_gae = use_gae

        self.steps: List[TrajectoryStep] = []
        self.episode_infos: List[Dict] = []

        self.returns: Optional[torch.Tensor] = None
        self.advantages: Optional[torch.Tensor] = None
        self.values: Optional[torch.Tensor] = None
        self.actions: Optional[torch.Tensor] = None
        self.old_action_log_probs: Optional[torch.Tensor] = None
        self.teacher_actions: Optional[torch.Tensor] = None

    def __len__(self):
        return len(self.steps)

    def insert_transition(self, obs, action, reward, done, value, log_prob, task_id, teacher_action=-1, next_obs=None):
        self.steps.append(TrajectoryStep(
            obs=obs,
            action=int(action),
            reward=float(reward),
            done=bool(done),
            value=float(value),
            log_prob=float(log_prob),
            task_id=int(task_id),
            teacher_action=int(teacher_action),
            next_obs=next_obs,
        ))

    def finish_episode(self, episode_info):
        self.episode_infos.append(episode_info)

    def compute_returns_and_advantages(self, last_value=0.0):
        n = len(self.steps)
        if n == 0:
            self.returns = torch.zeros(0, 1)
            self.advantages = torch.zeros(0, 1)
            self.values = torch.zeros(0, 1)
            self.actions = torch.zeros(0, 1, dtype=torch.long)
            self.old_action_log_probs = torch.zeros(0, 1)
            self.teacher_actions = torch.zeros(0, 1, dtype=torch.long)
            return

        rewards = torch.tensor([s.reward for s in self.steps], dtype=torch.float32)
        dones = torch.tensor([float(s.done) for s in self.steps], dtype=torch.float32)
        values = torch.tensor([s.value for s in self.steps], dtype=torch.float32)
        old_log_probs = torch.tensor([s.log_prob for s in self.steps], dtype=torch.float32)
        actions = torch.tensor([s.action for s in self.steps], dtype=torch.long)
        teacher_actions = torch.tensor([s.teacher_action for s in self.steps], dtype=torch.long)

        returns = torch.zeros_like(rewards)
        advantages = torch.zeros_like(rewards)

        if self.use_gae:
            gae = 0.0
            next_value = float(last_value)
            for t in reversed(range(n)):
                non_terminal = 1.0 - dones[t]
                delta = rewards[t] + self.gamma * next_value * non_terminal - values[t]
                gae = delta + self.gamma * self.gae_lambda * non_terminal * gae
                advantages[t] = gae
                returns[t] = advantages[t] + values[t]
                next_value = values[t].item()
        else:
            ret = float(last_value)
            for t in reversed(range(n)):
                ret = rewards[t] + self.gamma * ret * (1.0 - dones[t])
                returns[t] = ret
            advantages = returns - values

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)

        self.returns = returns.view(-1, 1)
        self.advantages = advantages.view(-1, 1)
        self.values = values.view(-1, 1)
        self.actions = actions.view(-1, 1)
        self.old_action_log_probs = old_log_probs.view(-1, 1)
        self.teacher_actions = teacher_actions.view(-1, 1)

    def sample_mini_batches(self, num_mini_batch, max_graph_nodes_per_mini_batch=0):
        n = len(self.steps)
        if n == 0:
            return

        indices = list(range(n))
        random.shuffle(indices)

        mini_batch_size = max(1, math.ceil(n / max(1, num_mini_batch)))
        max_graph_nodes = int(max_graph_nodes_per_mini_batch or 0)
        batch = []
        batch_nodes = 0
        for idx in indices:
            obs = self.steps[idx].obs
            sample_nodes = int(obs['node_feats'].size(0)) if isinstance(obs, dict) and 'node_feats' in obs else 1
            would_exceed_count = len(batch) >= mini_batch_size
            would_exceed_nodes = (
                max_graph_nodes > 0
                and batch
                and batch_nodes + sample_nodes > max_graph_nodes
            )
            if would_exceed_count or would_exceed_nodes:
                yield batch
                batch = []
                batch_nodes = 0
            batch.append(idx)
            batch_nodes += sample_nodes
        if batch:
            yield batch

    def get_batch(self, indices):
        obs_batch = [self.steps[i].obs for i in indices]
        actions_batch = self.actions[indices]
        value_preds_batch = self.values[indices]
        return_batch = self.returns[indices]
        old_action_log_probs_batch = self.old_action_log_probs[indices]
        adv_batch = self.advantages[indices]
        teacher_actions_batch = self.teacher_actions[indices]

        return {
            'obs_batch': obs_batch,
            'actions_batch': actions_batch,
            'value_preds_batch': value_preds_batch,
            'return_batch': return_batch,
            'old_action_log_probs_batch': old_action_log_probs_batch,
            'adv_batch': adv_batch,
            'teacher_actions_batch': teacher_actions_batch,
        }

    def clear(self):
        self.steps.clear()
        self.episode_infos.clear()
        self.returns = None
        self.advantages = None
        self.values = None
        self.actions = None
        self.old_action_log_probs = None
        self.teacher_actions = None
