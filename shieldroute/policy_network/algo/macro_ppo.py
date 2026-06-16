import time

import torch
import torch.nn as nn
import torch.optim as optim


class MacroPPO:
    def __init__(
        self,
        actor_critic,
        clip_param,
        ppo_epoch,
        num_mini_batch,
        value_loss_coef,
        entropy_coef,
        lr=None,
        eps=None,
        max_grad_norm=None,
        use_clipped_value_loss=True,
        teacher_loss_coef=0.0,
        max_graph_nodes_per_minibatch=12000,
    ):
        self.actor_critic = actor_critic

        self.clip_param = clip_param
        self.ppo_epoch = ppo_epoch
        self.num_mini_batch = num_mini_batch

        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef

        self.lr = lr
        self.eps = eps

        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.teacher_loss_coef = float(teacher_loss_coef)
        self.max_graph_nodes_per_minibatch = int(max_graph_nodes_per_minibatch or 0)

        self.optimizer = optim.Adam(actor_critic.parameters(), lr=lr, eps=eps)
        self.last_update_profile = {}

    def reset_optimizer(self):
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=self.lr, eps=self.eps)

    def update(self, buffer):
        profile = {
            'ppo_return_time': 0.0,
            'ppo_batch_build_time': 0.0,
            'ppo_eval_forward_time': 0.0,
            'ppo_loss_time': 0.0,
            'ppo_backward_time': 0.0,
            'ppo_optimizer_time': 0.0,
            'ppo_minibatches': 0,
        }
        if hasattr(self.actor_critic, 'reset_evaluate_profile'):
            self.actor_critic.reset_evaluate_profile()

        # Compute bootstrap value for non-terminal truncation
        return_start = time.time()
        last_value = 0.0
        if len(buffer) > 0 and not buffer.steps[-1].done:
            with torch.no_grad():
                last_obs = buffer.steps[-1].next_obs or buffer.steps[-1].obs
                last_value = float(self.actor_critic.get_value(last_obs).item())
        buffer.compute_returns_and_advantages(last_value=last_value)
        profile['ppo_return_time'] += time.time() - return_start
        if len(buffer) == 0:
            self.last_update_profile = profile
            return 0.0, 0.0, 0.0, 0.0

        value_loss_epoch = 0.0
        action_loss_epoch = 0.0
        dist_entropy_epoch = 0.0
        teacher_loss_epoch = 0.0
        num_updates = 0

        for _ in range(self.ppo_epoch):
            for indices in buffer.sample_mini_batches(
                self.num_mini_batch,
                max_graph_nodes_per_mini_batch=self.max_graph_nodes_per_minibatch,
            ):
                batch_start = time.time()
                batch = buffer.get_batch(indices)
                device = next(self.actor_critic.parameters()).device
                for key in (
                    'actions_batch',
                    'value_preds_batch',
                    'return_batch',
                    'old_action_log_probs_batch',
                    'adv_batch',
                    'teacher_actions_batch',
                ):
                    batch[key] = batch[key].to(device)
                teacher_actions = batch['teacher_actions_batch'] if self.teacher_loss_coef > 0.0 else None
                profile['ppo_batch_build_time'] += time.time() - batch_start

                eval_start = time.time()
                eval_result = self.actor_critic.evaluate_actions(
                    batch['obs_batch'], batch['actions_batch'], teacher_actions
                )
                if teacher_actions is None:
                    values, action_log_probs, dist_entropy = eval_result
                    teacher_loss = torch.zeros((), dtype=torch.float32, device=device)
                else:
                    values, action_log_probs, dist_entropy, teacher_loss = eval_result
                profile['ppo_eval_forward_time'] += time.time() - eval_start

                loss_start = time.time()
                ratio = torch.exp(action_log_probs - batch['old_action_log_probs_batch'])
                surr1 = ratio * batch['adv_batch']
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * batch['adv_batch']
                action_loss = -torch.min(surr1, surr2).mean()

                if self.use_clipped_value_loss:
                    value_pred_clipped = batch['value_preds_batch'] + (
                        values - batch['value_preds_batch']
                    ).clamp(-self.clip_param, self.clip_param)
                    value_losses = (values - batch['return_batch']).pow(2)
                    value_losses_clipped = (value_pred_clipped - batch['return_batch']).pow(2)
                    value_loss = 0.5 * torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = 0.5 * (batch['return_batch'] - values).pow(2).mean()

                self.optimizer.zero_grad()
                total_loss = (
                    value_loss * self.value_loss_coef
                    + action_loss
                    - dist_entropy * self.entropy_coef
                    + teacher_loss * self.teacher_loss_coef
                )
                profile['ppo_loss_time'] += time.time() - loss_start

                backward_start = time.time()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                profile['ppo_backward_time'] += time.time() - backward_start

                optimizer_start = time.time()
                self.optimizer.step()
                profile['ppo_optimizer_time'] += time.time() - optimizer_start

                value_loss_epoch += value_loss.item()
                action_loss_epoch += action_loss.item()
                dist_entropy_epoch += dist_entropy.item()
                teacher_loss_epoch += teacher_loss.item()
                num_updates += 1
                profile['ppo_minibatches'] += 1

        value_loss_epoch /= max(1, num_updates)
        action_loss_epoch /= max(1, num_updates)
        dist_entropy_epoch /= max(1, num_updates)
        teacher_loss_epoch /= max(1, num_updates)

        if hasattr(self.actor_critic, 'consume_evaluate_profile'):
            eval_profile = self.actor_critic.consume_evaluate_profile()
            for key, value in eval_profile.items():
                profile[f'ppo_{key}'] = value
        self.last_update_profile = profile
        return value_loss_epoch, action_loss_epoch, dist_entropy_epoch, teacher_loss_epoch
