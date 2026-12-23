"""Core RCOF network architecture: multi-view autoencoders, evidential heads, and fusion."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ViewEncoder(nn.Module):
    """View-specific MLP encoder with Batch Normalization and ReLU activations."""

    def __init__(self, in_dim, latent_dim, hidden_dims):
        super().__init__()
        layers = []
        prev_dim = in_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU(inplace=True))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ViewDecoder(nn.Module):
    """Symmetric view-specific MLP decoder for multi-view feature reconstruction."""

    def __init__(self, in_dim, latent_dim, hidden_dims):
        super().__init__()
        layers = []
        prev_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU(inplace=True))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, in_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class EvidentialClusterHead(nn.Module):
    """
    Evidential clustering head G_e^v producing non-negative evidence e_i^v >= 0.
    Under Subjective Logic, Dirichlet parameters alpha = e + 1 yield belief masses
    b = e / S, expected probabilities p = alpha / S, and evidential confidence c = 1 - K / S.
    """

    def __init__(self, latent_dim, n_clusters):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU(inplace=True),
        )
        self.evidence_layer = nn.Sequential(
            nn.Linear(latent_dim, n_clusters),
            nn.Softplus(),
        )

    def forward(self, z):
        return self.evidence_layer(self.projector(z))


class RCOFModel(nn.Module):
    """
    RCOF Multi-View Network:
      - View-specific autoencoders {E^v, D^v}
      - View-specific evidential clustering heads {G_e^v}
      - Rarity- and confidence-guided adaptive view fusion
    """

    def __init__(self, in_dims, latent_dim, hidden_dims, n_clusters, rarity_fusion_alpha=1.0):
        super().__init__()
        self.n_views = len(in_dims)
        self.n_clusters = n_clusters
        self.latent_dim = latent_dim
        self.rarity_fusion_alpha = rarity_fusion_alpha

        self.encoders = nn.ModuleList([
            ViewEncoder(d, latent_dim, hidden_dims) for d in in_dims
        ])
        self.decoders = nn.ModuleList([
            ViewDecoder(d, latent_dim, hidden_dims) for d in in_dims
        ])
        self.cluster_heads = nn.ModuleList([
            EvidentialClusterHead(latent_dim, n_clusters) for _ in range(self.n_views)
        ])

        # Unsupervised dynamic cluster rarity r_k in [0, 1]
        self.register_buffer('cluster_rarity', torch.zeros(n_clusters, dtype=torch.float32))

    def set_cluster_rarity(self, cluster_rarity):
        rarity_t = torch.as_tensor(cluster_rarity, dtype=torch.float32, device=self.cluster_rarity.device)
        self.cluster_rarity.copy_(rarity_t)

    def encode_views(self, xs):
        zs = [self.encoders[v](xs[v]) for v in range(self.n_views)]
        zs_norm = [F.normalize(z, p=2, dim=1) for z in zs]
        return zs, zs_norm

    def fuse_opinions(self, evidences, zs_norm=None):
        """Perform rarity- and confidence-guided view fusion (Eqs. 8-11)."""
        e_stack = torch.stack(evidences, dim=0)  # (V, B, K)
        alpha_stack = e_stack + 1.0
        S_stack = torch.sum(alpha_stack, dim=-1, keepdim=True)  # (V, B, 1)
        probs_stack = alpha_stack / S_stack
        belief_stack = e_stack / S_stack
        confidence = 1.0 - (self.n_clusters / S_stack)  # c_i^v in [0, 1)

        if self.n_views > 1:
            rarity_vec = self.cluster_rarity.view(1, 1, self.n_clusters)
            rare_response = torch.sum(belief_stack * rarity_vec, dim=-1, keepdim=True)
            view_scores = confidence * (1.0 + self.rarity_fusion_alpha * rare_response)
            view_weights = F.softmax(view_scores, dim=0)  # (V, B, 1)
        else:
            view_weights = torch.ones((1, e_stack.shape[1], 1), dtype=e_stack.dtype, device=e_stack.device)

        evidence_a = torch.sum(view_weights * e_stack, dim=0)  # (B, K)
        alpha_a = evidence_a + 1.0
        S_a = torch.sum(alpha_a, dim=-1, keepdim=True)
        prob_a = alpha_a / S_a
        confidence_a = 1.0 - (self.n_clusters / S_a)

        z_fused = None
        if zs_norm is not None:
            z_stack = torch.stack(zs_norm, dim=0)
            z_fused = F.normalize(torch.sum(view_weights * z_stack, dim=0), p=2, dim=1)

        return {
            'evidence_a': evidence_a,
            'prob_a': prob_a,
            'confidence_a': confidence_a,
            'view_probs': [probs_stack[v] for v in range(self.n_views)],
            'view_beliefs': [belief_stack[v] for v in range(self.n_views)],
            'view_confidences': [confidence[v].squeeze(-1) for v in range(self.n_views)],
            'view_weights': view_weights,
            'z_fused': z_fused,
        }

    def forward(self, xs):
        zs, zs_norm = self.encode_views(xs)
        rxs = [self.decoders[v](zs[v]) for v in range(self.n_views)]
        evidences = [self.cluster_heads[v](zs[v]) for v in range(self.n_views)]
        fused = self.fuse_opinions(evidences, zs_norm=zs_norm)
        fused.update({
            'zs': zs,
            'zs_norm': zs_norm,
            'rxs': rxs,
            'evidences': evidences,
        })
        return fused
