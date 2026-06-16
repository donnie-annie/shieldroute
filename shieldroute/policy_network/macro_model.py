import torch
import torch.nn as nn
import torch.nn.functional as F

from policy_network.macro_distributions import MaskedNeighborSelfDist


class EdgeAwareGATLayer(nn.Module):
    def __init__(self, node_dim, edge_dim, task_dim, hidden_dim, n_heads=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"
        self.head_dim = hidden_dim // n_heads

        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.msg_proj = nn.Linear(node_dim, hidden_dim)

        # Multi-head attention scoring
        self.attn_mlp = nn.Sequential(
            nn.Linear(self.head_dim * 2 + edge_dim + task_dim, self.head_dim),
            nn.LeakyReLU(),
            nn.Linear(self.head_dim, 1),
        )

        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
        )

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, node_feats, edge_index, edge_attr, task_hidden):
        n = node_feats.size(0)
        e = edge_index.size(1)
        # Handle cases where input is already projected (for deep layers)
        if node_feats.size(-1) == self.hidden_dim:
            h = node_feats
        else:
            h = self.node_proj(node_feats)

        h_multi = h.view(n, self.n_heads, self.head_dim)

        src = edge_index[0]
        dst = edge_index[1]

        src_h = h_multi[src]
        dst_h = h_multi[dst]

        # Support both single task_hidden [task_dim] and pre-expanded [E, task_dim]
        if task_hidden.dim() == 1:
            task_rep = task_hidden.unsqueeze(0).expand(e, -1)
        else:
            task_rep = task_hidden
        task_rep_multi = task_rep.unsqueeze(1).expand(-1, self.n_heads, -1)

        edge_attr_multi = edge_attr.unsqueeze(1).expand(-1, self.n_heads, -1)

        attn_input = torch.cat([src_h, dst_h, edge_attr_multi, task_rep_multi], dim=-1)
        edge_score = self.attn_mlp(attn_input).squeeze(-1) / (self.head_dim ** 0.5)

        dst_expanded = dst.unsqueeze(1).expand(-1, self.n_heads)

        max_init = torch.full((n, self.n_heads), -1e9, dtype=edge_score.dtype, device=edge_score.device)
        max_score = torch.scatter_reduce(max_init, 0, dst_expanded, edge_score, reduce='amax', include_self=True)

        exp_score = torch.exp(edge_score - max_score[dst])

        head_offsets = torch.arange(self.n_heads, device=edge_score.device)
        flat_dst_indices = (dst.unsqueeze(1) * self.n_heads + head_offsets).reshape(-1)

        denom_flat = torch.zeros(n * self.n_heads, dtype=edge_score.dtype, device=edge_score.device)
        denom_flat = torch.index_add(denom_flat, 0, flat_dst_indices, exp_score.reshape(-1))
        denom_per_dst = denom_flat.view(n, self.n_heads)

        alpha = exp_score / (denom_per_dst[dst] + 1e-12)

        # Message Preparation (msg_proj handles all input dimensions)
        msg_multi = self.msg_proj(node_feats).view(n, self.n_heads, self.head_dim)[src]

        weighted_msg = (alpha.unsqueeze(-1) * msg_multi).view(e, self.hidden_dim)
        agg = torch.zeros((n, self.hidden_dim), dtype=h.dtype, device=h.device)
        agg = torch.index_add(agg, 0, dst, weighted_msg)

        indegree = torch.zeros((n,), dtype=h.dtype, device=h.device)
        indegree.index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
        isolated = (indegree <= 0)
        if torch.any(isolated):
            agg[isolated] = h[isolated]

        out = self.update(torch.cat([h, agg], dim=-1))
        return self.norm(out)


class EdgeAwareGATEncoder(nn.Module):
    def __init__(self, node_dim, edge_dim, task_hidden_dim, hidden_dim, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList()
        # Layer 1
        self.layers.append(EdgeAwareGATLayer(node_dim, edge_dim, task_hidden_dim, hidden_dim))
        # Subsequent Layers
        for _ in range(num_layers - 1):
            self.layers.append(EdgeAwareGATLayer(hidden_dim, edge_dim, task_hidden_dim, hidden_dim))
        # Learnable residual weights (JK-Net style) — initialized uniform
        self.residual_weights = nn.Parameter(torch.ones(num_layers))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, node_feats, edge_index, edge_attr, task_hidden, shortest_hop_dist=None):
        h = node_feats
        residuals = []
        for i, layer in enumerate(self.layers):
            h = layer(h, edge_index, edge_attr, task_hidden)
            residuals.append(h)

        # Learnable weighted residual aggregation
        weights = F.softmax(self.residual_weights, dim=0)
        out = sum(w * r for w, r in zip(weights, residuals))
        return self.norm(out)


class GraphBiasTransformerLayer(nn.Module):
    def __init__(self, hidden_dim, n_heads=4, ff_dim=256, dropout=0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
        )

    def forward(self, x, attn_bias=None):
        x_batch = x.unsqueeze(0)
        attn_out, _ = self.attn(
            x_batch,
            x_batch,
            x_batch,
            attn_mask=attn_bias,
            need_weights=False,
        )
        h = self.norm1(x + self.dropout(attn_out.squeeze(0)))
        return self.norm2(h + self.dropout(self.ff(h)))


class GlobalNodeTransformer(nn.Module):
    def __init__(
        self,
        base_encoder,
        hidden_dim,
        task_hidden_dim,
        num_layers=1,
        n_heads=4,
        ff_dim=256,
        dropout=0.0,
        max_nodes=512,
        use_distance_bias=False,
        distance_bias_weight=1.0,
        attn_radius=0,
    ):
        super().__init__()
        self.base_encoder = base_encoder
        self.max_nodes = int(max_nodes)
        self.use_distance_bias = bool(use_distance_bias)
        self.distance_bias_weight = float(distance_bias_weight)
        self.attn_radius = int(attn_radius)
        self.task_bias = nn.Linear(task_hidden_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                GraphBiasTransformerLayer(
                    hidden_dim=hidden_dim,
                    n_heads=n_heads,
                    ff_dim=ff_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def _build_attn_bias(self, shortest_hop_dist, n, device, dtype):
        if not self.use_distance_bias or shortest_hop_dist is None:
            return None

        dist = shortest_hop_dist[:n, :n].to(device=device, dtype=dtype)
        finite = torch.isfinite(dist)
        finite_values = dist[finite]
        max_dist = torch.clamp(finite_values.max(), min=1.0) if finite_values.numel() else torch.tensor(1.0, device=device, dtype=dtype)
        dist_norm = torch.clamp(dist, min=0.0, max=max_dist) / max_dist
        bias = -self.distance_bias_weight * dist_norm
        bias = torch.where(finite, bias, torch.full_like(bias, -1e4))

        if self.attn_radius > 0:
            bias = torch.where(dist <= float(self.attn_radius), bias, torch.full_like(bias, -1e4))

        diag = torch.arange(n, device=device)
        bias[diag, diag] = 0.0
        return bias

    def forward(self, node_feats, edge_index, edge_attr, task_hidden, shortest_hop_dist=None):
        h = self.base_encoder(node_feats, edge_index, edge_attr, task_hidden, shortest_hop_dist=shortest_hop_dist)
        if h.size(0) > self.max_nodes:
            return h

        x = h + self.task_bias(task_hidden).unsqueeze(0)
        attn_bias = self._build_attn_bias(shortest_hop_dist, h.size(0), h.device, h.dtype)
        for layer in self.layers:
            x = layer(x, attn_bias=attn_bias)
        return self.norm(h + x)


class TaskFusionActorHead(nn.Module):
    def __init__(self, hidden_dim, task_hidden_dim, cand_edge_dim=3):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2 + task_hidden_dim + cand_edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, current_hidden, candidate_hidden, task_hidden, cand_edge_feat):
        k = candidate_hidden.size(0)
        cur_rep = current_hidden.unsqueeze(0).expand(k, -1)
        task_rep = task_hidden.unsqueeze(0).expand(k, -1)
        score = self.fuse(torch.cat([cur_rep, candidate_hidden, task_rep, cand_edge_feat], dim=-1)).squeeze(-1)
        return score


class AttentionGlobalCritic(nn.Module):
    def __init__(self, hidden_dim, task_hidden_dim):
        super().__init__()
        self.query = nn.Linear(task_hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim + task_hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, all_node_hidden, task_hidden):
        q = self.query(task_hidden)
        k = self.key(all_node_hidden)
        score = torch.matmul(k, q) / (k.size(-1) ** 0.5)
        alpha = F.softmax(score, dim=0)
        pooled = torch.sum(alpha.unsqueeze(-1) * all_node_hidden, dim=0)
        value = self.value_head(torch.cat([pooled, task_hidden], dim=-1))
        return value


class MLPEncoder(nn.Module):
    def __init__(self, node_dim, task_hidden_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(node_dim + task_hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
    def forward(self, node_feats, edge_index, edge_attr, task_hidden, shortest_hop_dist=None,
                num_nodes_per_graph=None):
        n = node_feats.size(0)
        if task_hidden.dim() == 1:
            t = task_hidden.unsqueeze(0).expand(n, -1)
        elif num_nodes_per_graph is not None:
            # Batched mode: task_hidden is [B, task_dim], expand to [B*N, task_dim]
            B = task_hidden.size(0)
            t = task_hidden.unsqueeze(1).expand(-1, num_nodes_per_graph, -1).reshape(n, -1)
        else:
            t = task_hidden
        return self.net(torch.cat([node_feats, t], dim=-1))

class MacroPolicy(nn.Module):
    def __init__(self, env_meta, hidden_dim=128, task_hidden_dim=128):
        super().__init__()
        self.node_dim = env_meta['node_feat_dim']
        self.edge_dim = env_meta['edge_feat_dim']
        self.task_dim = env_meta['task_feat_dim']
        self.candidate_edge_feat_dim = int(env_meta.get('candidate_edge_feat_dim', 3))
        self.teacher_loss_mask_mode = str(env_meta.get('teacher_loss_mask_mode', 'all')).lower()

        self.task_encoder = nn.Sequential(
            nn.Linear(self.task_dim, task_hidden_dim),
            nn.ReLU(),
            nn.Linear(task_hidden_dim, task_hidden_dim),
            nn.ReLU(),
        )

        num_layers = int(env_meta.get('gat_layers', 2))
        self.use_gat = bool(env_meta.get('use_gat', True))
        self.use_transformer = bool(env_meta.get('use_transformer', False))

        if self.use_gat:
            base_encoder = EdgeAwareGATEncoder(
                node_dim=self.node_dim,
                edge_dim=self.edge_dim,
                task_hidden_dim=task_hidden_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers
            )
        else:
            base_encoder = MLPEncoder(
                node_dim=self.node_dim,
                task_hidden_dim=task_hidden_dim,
                hidden_dim=hidden_dim
            )

        if self.use_transformer:
            self.encoder = GlobalNodeTransformer(
                base_encoder=base_encoder,
                hidden_dim=hidden_dim,
                task_hidden_dim=task_hidden_dim,
                num_layers=int(env_meta.get('transformer_layers', 1)),
                n_heads=int(env_meta.get('transformer_heads', 4)),
                ff_dim=int(env_meta.get('transformer_ff_dim', hidden_dim * 2)),
                dropout=float(env_meta.get('transformer_dropout', 0.0)),
                max_nodes=int(env_meta.get('transformer_max_nodes', 512)),
                use_distance_bias=bool(env_meta.get('transformer_use_distance_bias', False)),
                distance_bias_weight=float(env_meta.get('transformer_distance_bias_weight', 1.0)),
                attn_radius=int(env_meta.get('transformer_attn_radius', 0)),
            )
        else:
            self.encoder = base_encoder

        self.actor_head = TaskFusionActorHead(
            hidden_dim=hidden_dim,
            task_hidden_dim=task_hidden_dim,
            cand_edge_dim=self.candidate_edge_feat_dim,
        )
        self.critic_head = AttentionGlobalCritic(hidden_dim=hidden_dim, task_hidden_dim=task_hidden_dim)
        self.reset_evaluate_profile()

    def reset_evaluate_profile(self):
        self._evaluate_profile = {
            'eval_calls': 0,
            'batched_groups': 0,
            'fallback_groups': 0,
            'samples_batched': 0,
            'samples_fallback': 0,
            'batch_fallback_errors': 0,
        }

    def consume_evaluate_profile(self):
        profile = dict(self._evaluate_profile)
        self.reset_evaluate_profile()
        return profile

    def _forward_common(self, obs):
        node_feats = obs['node_feats']
        edge_index = obs['edge_index']
        edge_attr = obs['edge_attr']
        task_feat = obs['task_feat']
        current_node = int(obs['current_node'].item())
        candidate_nodes = obs['candidate_nodes']
        cand_edge_feat = obs['candidate_edge_feat']
        shortest_hop_dist = obs.get('shortest_hop_dist')

        task_hidden = self.task_encoder(task_feat)
        node_hidden = self.encoder(
            node_feats,
            edge_index,
            edge_attr,
            task_hidden,
            shortest_hop_dist=shortest_hop_dist,
        )

        current_hidden = node_hidden[current_node]
        candidate_hidden = node_hidden[candidate_nodes]
        logits = self.actor_head(current_hidden, candidate_hidden, task_hidden, cand_edge_feat)
        value = self.critic_head(node_hidden, task_hidden)
        return value, logits

    def act(self, obs, deterministic=False):
        value, logits = self._forward_common(obs)
        dist = MaskedNeighborSelfDist(logits, obs['legal_action_mask'])
        if deterministic:
            action = dist.mode()
        else:
            action = dist.sample()
        action_log_prob = dist.log_probs(action)

        return value.view(1, 1), action.view(1, 1), action_log_prob.view(1, 1)

    def get_value(self, obs):
        value, _ = self._forward_common(obs)
        return value.view(1, 1)

    def _teacher_cross_entropy(self, logits, legal_mask, teacher_action):
        if teacher_action < 0 or teacher_action >= logits.numel():
            return None
        target = torch.tensor([teacher_action], dtype=torch.long, device=logits.device)
        if self.teacher_loss_mask_mode != 'legal':
            return F.cross_entropy(logits.view(1, -1), target)
        legal_mask = legal_mask.to(logits.device)
        if legal_mask[teacher_action].item() <= 0:
            return None
        masked_logits = torch.where(
            legal_mask > 0,
            logits,
            torch.full_like(logits, -1e9),
        )
        return F.cross_entropy(masked_logits.view(1, -1), target)

    def evaluate_actions(self, obs_batch, actions_batch, teacher_actions_batch=None):
        B = len(obs_batch)
        device = next(self.parameters()).device
        self._evaluate_profile['eval_calls'] += 1

        if B == 0:
            values = torch.zeros(0, 1, dtype=torch.float32, device=device)
            action_log_probs = torch.zeros(0, 1, dtype=torch.float32, device=device)
            dist_entropy = torch.zeros((), dtype=torch.float32, device=device)
            if teacher_actions_batch is not None:
                teacher_loss = torch.zeros((), dtype=torch.float32, device=device)
                return values, action_log_probs, dist_entropy, teacher_loss
            return values, action_log_probs, dist_entropy

        values_out = [None] * B
        action_log_probs_out = [None] * B
        entropies_out = [None] * B
        teacher_losses = []

        def assign_group(group_indices, group_result):
            values, action_log_probs, entropies, group_teacher_losses = group_result
            for local_idx, global_idx in enumerate(group_indices):
                values_out[global_idx] = values[local_idx].view(1, 1)
                action_log_probs_out[global_idx] = action_log_probs[local_idx].view(1, 1)
                entropies_out[global_idx] = entropies[local_idx].view(())
            teacher_losses.extend(group_teacher_losses)

        if B > 1 and not self.use_transformer:
            groups = {}
            for idx, obs in enumerate(obs_batch):
                key = (
                    int(obs['node_feats'].size(0)),
                    int(obs['edge_index'].size(1)),
                    int(obs['node_feats'].size(-1)),
                    int(obs['edge_attr'].size(-1)),
                    int(obs['candidate_edge_feat'].size(-1)),
                )
                groups.setdefault(key, []).append(idx)

            for group_indices in groups.values():
                sub_obs = [obs_batch[i] for i in group_indices]
                sub_actions = actions_batch[group_indices]
                sub_teacher = teacher_actions_batch[group_indices] if teacher_actions_batch is not None else None
                if len(group_indices) > 1:
                    try:
                        group_result = self._evaluate_actions_batched_components(
                            sub_obs, sub_actions, sub_teacher
                        )
                        self._evaluate_profile['batched_groups'] += 1
                        self._evaluate_profile['samples_batched'] += len(group_indices)
                        assign_group(group_indices, group_result)
                        continue
                    except Exception:
                        self._evaluate_profile['batch_fallback_errors'] += 1

                group_result = self._evaluate_actions_loop_components(sub_obs, sub_actions, sub_teacher)
                self._evaluate_profile['fallback_groups'] += 1
                self._evaluate_profile['samples_fallback'] += len(group_indices)
                assign_group(group_indices, group_result)
        else:
            group_indices = list(range(B))
            group_result = self._evaluate_actions_loop_components(
                obs_batch, actions_batch, teacher_actions_batch
            )
            self._evaluate_profile['fallback_groups'] += 1
            self._evaluate_profile['samples_fallback'] += B
            assign_group(group_indices, group_result)

        values = torch.cat(values_out, dim=0)
        action_log_probs = torch.cat(action_log_probs_out, dim=0)
        dist_entropy = torch.mean(torch.stack(entropies_out))
        if teacher_actions_batch is not None:
            if teacher_losses:
                teacher_loss = torch.stack(teacher_losses).mean()
            else:
                teacher_loss = torch.zeros((), dtype=torch.float32, device=device)
            return values, action_log_probs, dist_entropy, teacher_loss
        return values, action_log_probs, dist_entropy

    def _evaluate_actions_loop_components(self, obs_batch, actions_batch, teacher_actions_batch=None):
        values = []
        action_log_probs = []
        entropies = []
        teacher_losses = []

        for idx, (obs, action) in enumerate(zip(obs_batch, actions_batch)):
            value, logits = self._forward_common(obs)
            dist = MaskedNeighborSelfDist(logits, obs['legal_action_mask'])
            values.append(value.view(1))
            action = action.to(logits.device)
            action_log_probs.append(dist.log_probs(action.view(()).long()).view(1))
            entropies.append(dist.entropy().view(1))

            if teacher_actions_batch is not None:
                teacher_action = int(teacher_actions_batch[idx].view(-1)[0].item())
                teacher_loss = self._teacher_cross_entropy(
                    logits,
                    obs['legal_action_mask'],
                    teacher_action,
                )
                if teacher_loss is not None:
                    teacher_losses.append(teacher_loss)

        values = torch.stack(values).view(-1, 1)
        action_log_probs = torch.stack(action_log_probs).view(-1, 1)
        entropies = torch.stack(entropies).view(-1)
        return values, action_log_probs, entropies, teacher_losses

    def _evaluate_actions_batched_components(self, obs_batch, actions_batch, teacher_actions_batch=None):
        """Batched evaluate_actions using the 'big disconnected graph' trick.

        All B graphs are combined into one large graph with B*N nodes and B*E
        edges by offsetting edge indices. This allows a single encoder forward
        pass instead of B separate ones. Graphs are already grouped by shape by
        the caller; each graph still keeps its own edge_index.
        """
        B = len(obs_batch)
        device = next(self.parameters()).device
        N = obs_batch[0]['node_feats'].size(0)
        E = obs_batch[0]['edge_index'].size(1)

        # --- 1. Batched task encoding ---
        task_feats = torch.stack([obs['task_feat'] for obs in obs_batch]).to(device)
        task_hiddens = self.task_encoder(task_feats)  # [B, task_hidden_dim]

        # --- 2. Build big disconnected graph ---
        all_node_feats = torch.stack(
            [obs['node_feats'] for obs in obs_batch]
        ).to(device).reshape(B * N, -1)

        all_edge_attr = torch.stack(
            [obs['edge_attr'] for obs in obs_batch]
        ).to(device).reshape(B * E, -1)

        offsets = torch.arange(B, device=device) * N
        flat_edge_index = torch.cat(
            [obs['edge_index'].to(device) + offsets[i] for i, obs in enumerate(obs_batch)], dim=1
        )  # [2, B*E]

        # Per-edge task_hidden: edge i*E..(i+1)*E -> graph i's task_hidden
        edge_graph_idx = torch.arange(B, device=device).repeat_interleave(E)
        flat_task_hidden = task_hiddens[edge_graph_idx]  # [B*E, task_hidden_dim]

        # --- 3. Single batched encoder forward ---
        if self.use_gat:
            flat_node_hidden = self.encoder(
                all_node_feats, flat_edge_index, all_edge_attr, flat_task_hidden
            )
        else:
            flat_node_hidden = self.encoder(
                all_node_feats, flat_edge_index, all_edge_attr,
                task_hiddens, num_nodes_per_graph=N
            )
        node_hiddens = flat_node_hidden.reshape(B, N, -1)  # [B, N, hidden]

        # --- 4. Batched critic (attention pooling via bmm) ---
        q = self.critic_head.query(task_hiddens)  # [B, hidden]
        k = self.critic_head.key(
            flat_node_hidden
        ).reshape(B, N, -1)  # [B, N, hidden]
        score = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1)  # [B, N]
        score = score / (k.size(-1) ** 0.5)
        alpha = F.softmax(score, dim=1)  # [B, N]
        pooled = (alpha.unsqueeze(-1) * node_hiddens).sum(dim=1)  # [B, hidden]
        values = self.critic_head.value_head(
            torch.cat([pooled, task_hiddens], dim=-1)
        )  # [B, 1]

        # --- 5. Batched actor with padded variable candidate sets ---
        current_nodes = torch.tensor(
            [int(obs['current_node'].item()) for obs in obs_batch],
            dtype=torch.long,
            device=device,
        )
        candidate_counts = [int(obs['candidate_nodes'].numel()) for obs in obs_batch]
        max_candidates = max(1, max(candidate_counts))
        hidden_dim = node_hiddens.size(-1)
        cand_edge_dim = obs_batch[0]['candidate_edge_feat'].size(-1)

        current_hidden = node_hiddens[torch.arange(B, device=device), current_nodes]
        padded_candidate_hidden = torch.zeros(
            B, max_candidates, hidden_dim, dtype=node_hiddens.dtype, device=device
        )
        padded_cand_edge_feat = torch.zeros(
            B, max_candidates, cand_edge_dim, dtype=node_hiddens.dtype, device=device
        )
        padded_legal_mask = torch.zeros(
            B, max_candidates, dtype=node_hiddens.dtype, device=device
        )

        for i, obs in enumerate(obs_batch):
            count = candidate_counts[i]
            candidate_nodes = obs['candidate_nodes'].to(device)
            padded_candidate_hidden[i, :count] = node_hiddens[i][candidate_nodes]
            padded_cand_edge_feat[i, :count] = obs['candidate_edge_feat'].to(device)
            padded_legal_mask[i, :count] = obs['legal_action_mask'].to(device)

        cur_rep = current_hidden.unsqueeze(1).expand(-1, max_candidates, -1)
        task_rep = task_hiddens.unsqueeze(1).expand(-1, max_candidates, -1)
        actor_input = torch.cat(
            [cur_rep, padded_candidate_hidden, task_rep, padded_cand_edge_feat],
            dim=-1,
        )
        logits = self.actor_head.fuse(
            actor_input.reshape(B * max_candidates, -1)
        ).view(B, max_candidates)

        masked_logits = torch.where(
            padded_legal_mask > 0,
            logits,
            torch.full_like(logits, -1e9),
        )
        log_probs_all = F.log_softmax(masked_logits, dim=-1)
        action_indices = actions_batch.to(device).view(-1, 1).long()
        action_log_probs = log_probs_all.gather(1, action_indices)
        probs = F.softmax(masked_logits, dim=-1)
        entropies = -(probs * log_probs_all).sum(dim=-1)

        teacher_losses = []

        if teacher_actions_batch is not None:
            for i in range(B):
                ta = int(teacher_actions_batch[i].view(-1)[0].item())
                if 0 <= ta < candidate_counts[i]:
                    target = torch.tensor([ta], dtype=torch.long, device=device)
                    teacher_logits = logits[i, :candidate_counts[i]]
                    if self.teacher_loss_mask_mode == 'legal':
                        if padded_legal_mask[i, ta].item() <= 0:
                            continue
                        teacher_logits = masked_logits[i, :candidate_counts[i]]
                    teacher_losses.append(
                        F.cross_entropy(teacher_logits.view(1, -1), target)
                    )
        return values, action_log_probs, entropies, teacher_losses

    def evaluate_teacher_loss(self, obs_batch, teacher_actions_batch):
        losses = []

        for obs, teacher_action in zip(obs_batch, teacher_actions_batch):
            teacher_action = int(teacher_action.view(-1)[0].item())
            if teacher_action < 0:
                continue
            _value, logits = self._forward_common(obs)
            if teacher_action >= logits.numel():
                continue
            teacher_loss = self._teacher_cross_entropy(
                logits,
                obs['legal_action_mask'],
                teacher_action,
            )
            if teacher_loss is not None:
                losses.append(teacher_loss)

        if not losses:
            device = next(self.parameters()).device
            return torch.zeros((), dtype=torch.float32, device=device)
        return torch.stack(losses).mean()
