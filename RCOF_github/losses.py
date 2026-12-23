"""Loss functions and unsupervised cluster rarity estimation for RCOF."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


def compute_dynamic_cluster_rarity(soft_probs, tau=0.3):
    """
    Estimate unsupervised dynamic cluster rarity r_k in [0, 1] and rarity-aware
    cluster weights omega_k^{cls} from soft cluster assignments (Eqs. 6-7).
    """
    soft_counts = torch.sum(soft_probs, dim=0)
    safe_counts = torch.clamp(soft_counts, min=1.0)
    n_max = torch.max(safe_counts)
    n_min = torch.min(safe_counts)

    if (n_max - n_min).item() < 1e-6:
        cluster_rarity = torch.zeros_like(safe_counts)
    else:
        log_ratio = torch.log(n_max / safe_counts + 1.0)
        max_log_ratio = torch.log(n_max / n_min + 1.0)
        cluster_rarity = log_ratio / (max_log_ratio + EPS)

    raw_weights = (n_max / safe_counts) ** tau
    cluster_weights = raw_weights / (torch.mean(raw_weights) + EPS)
    return cluster_rarity.detach(), cluster_weights.detach()


def kl_dirichlet(alpha, n_clusters):
    """Closed-form KL(Dir(alpha) || Dir(1))."""
    ones = torch.ones((1, n_clusters), dtype=alpha.dtype, device=alpha.device)
    sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
    first_term = (
        torch.lgamma(sum_alpha)
        - torch.lgamma(alpha).sum(dim=1, keepdim=True)
        + torch.lgamma(ones).sum(dim=1, keepdim=True)
        - torch.lgamma(ones.sum(dim=1, keepdim=True))
    )
    second_term = (
        (alpha - ones) * (torch.digamma(alpha) - torch.digamma(sum_alpha))
    ).sum(dim=1, keepdim=True)
    return first_term + second_term


def evidential_digamma_loss(
    alpha,
    target_onehot,
    epoch_num,
    n_clusters,
    annealing_step,
    sample_rarity=None,
    sample_weights=None,
    kl_relax=0.0,
):
    """Rarity-relaxed evidential digamma loss with sample weighting (Eq. 11)."""
    S = torch.sum(alpha, dim=1, keepdim=True)
    err = torch.sum(target_onehot * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)

    annealing_coef = min(1.0, float(epoch_num) / max(float(annealing_step), 1.0))
    hard_mask = F.one_hot(target_onehot.argmax(dim=1), n_clusters).to(dtype=alpha.dtype)
    kl_alpha = (alpha - 1.0) * (1.0 - hard_mask) + 1.0
    kl_div = annealing_coef * kl_dirichlet(kl_alpha, n_clusters)

    if sample_rarity is not None and kl_relax > 0.0:
        kl_scale = (1.0 - kl_relax * sample_rarity).view(-1, 1)
        kl_div = kl_div * kl_scale

    loss = err + kl_div
    if sample_weights is not None:
        w = sample_weights.view(-1, 1)
        return torch.sum(loss * w) / (torch.sum(w) + EPS)
    return torch.mean(loss)


def evidential_conflict_loss(evidences, sample_weights=None):
    """Rarity-weighted multi-view Degree of Conflict (DC) objective (Eqs. 12-13)."""
    n_views = len(evidences)
    if n_views <= 1:
        return torch.tensor(0.0, device=evidences[0].device)

    batch_size, n_clusters = evidences[0].shape
    device = evidences[0].device
    probs = torch.zeros((n_views, batch_size, n_clusters), device=device)
    conf = torch.zeros((n_views, batch_size), device=device)
    for v in range(n_views):
        alpha = evidences[v] + 1.0
        S = torch.sum(alpha, dim=1, keepdim=True)
        probs[v] = alpha / S
        conf[v] = 1.0 - torch.squeeze(n_clusters / S, dim=1)

    dc_sum = torch.zeros(batch_size, device=device)
    for v in range(n_views):
        pd = torch.sum(torch.abs(probs - probs[v]) / 2.0, dim=2) / (n_views - 1)
        joint_conf = conf[v] * conf
        dc_sum = dc_sum + torch.sum(pd * joint_conf, dim=0)
    dc = dc_sum / n_views

    if sample_weights is not None:
        w = sample_weights.view(-1)
        return torch.sum(dc * w) / (torch.sum(w) + EPS)
    return torch.mean(dc)


def dec_target_distribution(probs):
    """Hardened self-training target distribution Q (Eq. 21)."""
    weight = (probs ** 2) / (torch.sum(probs, dim=0, keepdim=True) + EPS)
    return (weight / (torch.sum(weight, dim=1, keepdim=True) + EPS)).detach()


def weighted_kl_self_training_loss(prob_a, target_q, sample_weights=None):
    """Reliability-weighted KL self-training objective L_ST (Eq. 22)."""
    p_safe = torch.clamp(prob_a, min=EPS, max=1.0)
    q_safe = torch.clamp(target_q, min=EPS, max=1.0)
    kl_per_sample = torch.sum(q_safe * (torch.log(q_safe) - torch.log(p_safe)), dim=1)
    if sample_weights is not None:
        w = sample_weights.view(-1)
        return torch.sum(kl_per_sample * w) / (torch.sum(w) + EPS)
    return torch.mean(kl_per_sample)


class InstanceAlignmentLoss(nn.Module):
    """Positive-pair cross-view cosine alignment loss (Eq. 4)."""

    def forward(self, z_i, z_j):
        z_i = F.normalize(z_i, p=2, dim=1)
        z_j = F.normalize(z_j, p=2, dim=1)
        return torch.mean(1.0 - torch.sum(z_i * z_j, dim=1))


class InfoNCEInstanceLoss(nn.Module):
    """Temperature-scaled instance contrastive alignment for multi-instance visual benchmarks."""

    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature
        self.ce = nn.CrossEntropyLoss()

    def forward(self, z_i, z_j):
        batch_size = z_i.size(0)
        z_i = F.normalize(z_i, p=2, dim=1)
        z_j = F.normalize(z_j, p=2, dim=1)
        logits = torch.matmul(z_i, z_j.t()) / self.temperature
        labels = torch.arange(batch_size, device=z_i.device)
        return 0.5 * (self.ce(logits, labels) + self.ce(logits.t(), labels))


class ClusterContrastiveLoss(nn.Module):
    """
    Belief-level cross-view cluster contrastive loss with normalized belief entropy
    regularization (Eqs. 19-20), applied on the rebalanced dataset in Stage 3.
    """

    def __init__(self, n_clusters, temperature=0.5):
        super().__init__()
        self.n_clusters = n_clusters
        self.temperature = temperature
        self.register_buffer('mask', self._build_mask(n_clusters))
        self.criterion = nn.CrossEntropyLoss(reduction='sum')

    @staticmethod
    def _build_mask(n_clusters):
        n_total = 2 * n_clusters
        mask = torch.ones((n_total, n_total), dtype=torch.bool)
        mask.fill_diagonal_(False)
        for k in range(n_clusters):
            mask[k, n_clusters + k] = False
            mask[n_clusters + k, k] = False
        return mask

    def forward(self, b_i, b_j, use_entropy_reg=True, entropy_weight=0.5):
        ne_loss = 0.0
        if use_entropy_reg:
            p_i = torch.sum(b_i, dim=0)
            p_i = p_i / (torch.sum(p_i) + EPS)
            ne_i = math.log(p_i.size(0)) + torch.sum(p_i * torch.log(torch.clamp(p_i, min=EPS)))

            p_j = torch.sum(b_j, dim=0)
            p_j = p_j / (torch.sum(p_j) + EPS)
            ne_j = math.log(p_j.size(0)) + torch.sum(p_j * torch.log(torch.clamp(p_j, min=EPS)))
            ne_loss = entropy_weight * (ne_i + ne_j)

        c_i = F.normalize(b_i.t(), p=2, dim=1)  # (K, B)
        c_j = F.normalize(b_j.t(), p=2, dim=1)  # (K, B)
        n_total = 2 * self.n_clusters
        c = torch.cat((c_i, c_j), dim=0)  # (2K, B)

        sim = torch.matmul(c, c.t()) / self.temperature
        sim_i_j = torch.diag(sim, self.n_clusters)
        sim_j_i = torch.diag(sim, -self.n_clusters)

        pos = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(n_total, 1)
        neg = sim[self.mask].reshape(n_total, -1)

        logits = torch.cat((pos, neg), dim=1)
        labels = torch.zeros(n_total, dtype=torch.long, device=c.device)
        clu_loss = self.criterion(logits, labels) / n_total
        return clu_loss + ne_loss
