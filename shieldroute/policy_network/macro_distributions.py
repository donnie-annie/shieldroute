import torch
import torch.nn.functional as F


class MaskedNeighborSelfDist:
    def __init__(self, logits: torch.Tensor, legal_action_mask: torch.Tensor, invalid_fill: float = -1e9):
        if logits.dim() != 1:
            logits = logits.view(-1)
        if legal_action_mask.dim() != 1:
            legal_action_mask = legal_action_mask.view(-1)

        self.logits = logits
        self.legal_action_mask = legal_action_mask.float()
        self.invalid_fill = invalid_fill

        masked_logits = torch.where(
            self.legal_action_mask > 0,
            self.logits,
            torch.full_like(self.logits, self.invalid_fill),
        )
        self.masked_logits = masked_logits
        self.dist = torch.distributions.Categorical(logits=self.masked_logits)

    def sample(self):
        return self.dist.sample()

    def mode(self):
        return torch.argmax(self.masked_logits)

    def log_probs(self, actions: torch.Tensor):
        return self.dist.log_prob(actions)

    def entropy(self):
        probs = F.softmax(self.masked_logits, dim=-1)
        entropy = -(probs * F.log_softmax(self.masked_logits, dim=-1)).sum(-1)
        return entropy
