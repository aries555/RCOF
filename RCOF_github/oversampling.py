"""Stage 2: Rarity- and confidence-guided cross-view synchronous oversampling (Section 3.3)."""

from collections import Counter
import torch
import torch.nn.functional as F

EPS = 1e-8


def compute_sample_conflict(evidences, n_clusters):
    """Compute sample-level multi-view Degree of Conflict DC_i in [0, 1] (Eq. 12)."""
    n_views = len(evidences)
    n_samples = evidences[0].shape[0]
    device = evidences[0].device
    if n_views <= 1:
        return torch.zeros(n_samples, device=device)

    probs = torch.zeros((n_views, n_samples, n_clusters), device=device)
    conf = torch.zeros((n_views, n_samples), device=device)
    for v in range(n_views):
        alpha = evidences[v] + 1.0
        S = torch.sum(alpha, dim=1, keepdim=True)
        probs[v] = alpha / S
        conf[v] = 1.0 - torch.squeeze(n_clusters / S, dim=1)

    conflict = torch.zeros(n_samples, device=device)
    for v in range(n_views):
        pd = torch.sum(torch.abs(probs - probs[v]) / 2.0, dim=2) / (n_views - 1)
        joint_conf = conf[v] * conf
        conflict = conflict + torch.sum(pd * joint_conf, dim=0)
    return torch.clamp(conflict / n_views, 0.0, 1.0)


def _select_core_samples(cluster_indices, prob_a, conflict, cluster_id, core_ratio=0.80):
    """
    Step 1: Conflict-discounted core filtering (Eq. 14).
    Retains the top core_ratio samples ranked by p_{i,k}^a * (1 - DC_i)
    while keeping at least min(|I_k|, 3) samples for ultra-rare clusters.
    """
    n_c = len(cluster_indices)
    if n_c <= 3 or core_ratio >= 1.0:
        return list(cluster_indices)

    idx_t = torch.tensor(cluster_indices, dtype=torch.long, device=prob_a.device)
    quality = prob_a[idx_t, cluster_id] * (1.0 - conflict[idx_t])
    keep_n = min(max(3, int(round(n_c * core_ratio))), n_c)
    top_pos = torch.topk(quality, k=keep_n, largest=True).indices.tolist()
    return [cluster_indices[p] for p in top_pos]


def _compute_structural_rarity_probs(core_indices, intra_dist, conflict, k_neighbors, temp=1.0):
    """
    Step 2: Structural rarity anchor sampling distribution (Eq. 16).
    Combines normalized k-NN sparsity within the core set with cross-view consistency.
    """
    n_c = len(core_indices)
    if n_c <= 1:
        return torch.ones(n_c, device=intra_dist.device)

    idx_t = torch.tensor(core_indices, dtype=torch.long, device=intra_dist.device)
    k = min(k_neighbors, n_c - 1)
    nearest_dists = torch.topk(-intra_dist, k + 1, largest=True, dim=1).values[:, 1:]
    sparsity = torch.mean(-nearest_dists, dim=1)

    s_min, s_max = torch.min(sparsity), torch.max(sparsity)
    if (s_max - s_min).item() > EPS:
        sparsity_norm = (sparsity - s_min) / (s_max - s_min + EPS)
    else:
        sparsity_norm = torch.full_like(sparsity, 0.5)

    structural_rarity = sparsity_norm * (1.0 - conflict[idx_t])
    return torch.softmax(structural_rarity / max(temp, 1e-3), dim=0)


def _select_neighbors_efficient(anchor_idx, core_indices, intra_dist_row, z_norm, e_norm, k_neighbors):
    """Select anchor + k_neighbors nearest neighbors in hybrid latent-evidence space (Eq. 15)."""
    total_n = z_norm.shape[0]
    k_total = min(k_neighbors + 1, total_n)

    if len(core_indices) <= 1:
        dist_row = (
            torch.cdist(z_norm[anchor_idx:anchor_idx + 1], z_norm, p=2).squeeze(0)
            + 0.5 * torch.cdist(e_norm[anchor_idx:anchor_idx + 1], e_norm, p=2).squeeze(0)
        )
        return torch.topk(-dist_row, k_total, largest=True).indices

    same_t = torch.tensor(core_indices, dtype=torch.long, device=z_norm.device)
    k_same = min(k_total, len(core_indices))
    same_nearest = same_t[torch.topk(-intra_dist_row, k_same, largest=True).indices]

    if k_same >= k_total:
        return same_nearest

    dist_row = (
        torch.cdist(z_norm[anchor_idx:anchor_idx + 1], z_norm, p=2).squeeze(0)
        + 0.5 * torch.cdist(e_norm[anchor_idx:anchor_idx + 1], e_norm, p=2).squeeze(0)
    )
    global_order = torch.topk(-dist_row, min(total_n, k_total + k_same + 8), largest=True).indices
    mask = ~(global_order.unsqueeze(1) == same_nearest.unsqueeze(0)).any(dim=1)
    extra = global_order[mask][:k_total - k_same]
    return torch.cat((same_nearest, extra), dim=0)


def _compute_synthesis_quota(cluster_size, max_count, oversample_ratio=1.0, max_oversample=None):
    """Compute synthetic sample quota M_k for a minority pseudo-cluster."""
    gap = max_count - cluster_size
    if gap <= 0 or oversample_ratio <= 0.0:
        return 0
    quota = int(round(float(oversample_ratio) * gap))
    if max_oversample is not None and float(max_oversample) > 0.0:
        quota = min(quota, int(round(float(max_oversample) * cluster_size)))
    return max(0, quota)


@torch.no_grad()
def rarity_confidence_oversampling(
    X_views,
    pseudo_labels,
    z_fused,
    evidences,
    evidence_a,
    prob_a,
    cluster_rarity,
    n_clusters,
    k_neighbors=5,
    core_ratio=0.80,
    rarity_eta=0.5,
    dirichlet_kappa=25.0,
    anchor_temp=1.0,
    oversample_ratio=1.0,
    max_oversample=None,
):
    """
    Rarity- and Confidence-Guided Cross-View Synchronous Oversampling (Section 3.3):
      1. Conflict-discounted core filtering (Eq. 14)
      2. Structural rarity anchor sampling in hybrid latent-evidence space (Eqs. 15-16)
      3. Rarity-modulated confidence risk & consensus Dirichlet sampling (Eqs. 17-19)
      4. Cross-view synchronous feature synthesis & within-cluster reliability weighting (Eqs. 20-21)

    Returns:
      X_syn: List[Tensor] of synthesized multi-view features in each view's native space
      Y_syn: Tensor of pseudo-cluster assignments for synthesized samples
      W_syn: Tensor of within-cluster normalized reliability weights in [0.5, 1.5]
    """
    n_views = len(X_views)
    device = X_views[0].device

    unique_clusters = torch.unique(pseudo_labels).tolist()
    if len(unique_clusters) <= 1:
        empty_x = [torch.empty((0, xv.shape[1]), dtype=xv.dtype, device=device) for xv in X_views]
        return (
            empty_x,
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
        )

    full_cluster_indices = {}
    for k in unique_clusters:
        idx = torch.nonzero(pseudo_labels == k).squeeze()
        full_cluster_indices[k] = [idx.item()] if idx.ndimension() == 0 else idx.tolist()

    max_count = max(len(v) for v in full_cluster_indices.values())
    z_norm = F.normalize(z_fused, p=2, dim=1)
    e_norm = F.normalize(evidence_a + 1e-6, p=2, dim=1)
    conflict = compute_sample_conflict(evidences, n_clusters)
    rarity_vec = torch.as_tensor(cluster_rarity, dtype=torch.float32, device=device)

    X_syn_lists = [[] for _ in range(n_views)]
    Y_syn_list = []
    W_syn_list = []

    for k in unique_clusters:
        full_idx = full_cluster_indices[k]
        quota = _compute_synthesis_quota(
            len(full_idx),
            max_count,
            oversample_ratio=oversample_ratio,
            max_oversample=max_oversample,
        )
        if quota <= 0:
            continue

        # Step 1: Conflict-discounted core set C_k
        core_idx = _select_core_samples(full_idx, prob_a, conflict, k, core_ratio=core_ratio)
        r_k = float(rarity_vec[k].item())
        deficit_scale = 1.0 - rarity_eta * r_k

        # Step 2: Structural rarity anchor sampling
        core_t = torch.tensor(core_idx, dtype=torch.long, device=device)
        if len(core_idx) > 1:
            z_c = z_norm[core_t]
            e_c = e_norm[core_t]
            intra_dist = torch.cdist(z_c, z_c, p=2) + 0.5 * torch.cdist(e_c, e_c, p=2)
            anchor_probs = _compute_structural_rarity_probs(
                core_idx, intra_dist, conflict, k_neighbors, temp=anchor_temp
            )
            sampled_pos = torch.multinomial(anchor_probs, num_samples=quota, replacement=True).tolist()
        else:
            intra_dist = None
            sampled_pos = [0] * quota

        cluster_raw_qualities = []
        for anchor_pos, cnt in Counter(sampled_pos).items():
            anchor_idx = core_idx[anchor_pos]
            intra_row = intra_dist[anchor_pos] if intra_dist is not None else None
            nearest_idx = _select_neighbors_efficient(
                anchor_idx, core_idx, intra_row, z_norm, e_norm, k_neighbors
            )
            k_nn = nearest_idx.shape[0]

            # Step 3: Rarity-modulated confidence risk and consensus neighbor weights
            consensus_pref = torch.zeros(k_nn, dtype=torch.float32, device=device)
            consensus_quality = torch.zeros(k_nn, dtype=torch.float32, device=device)
            view_conf_sum = 0.0

            for v in range(n_views):
                e_anc = evidences[v][anchor_idx].unsqueeze(0)
                e_nei = evidences[v][nearest_idx]
                e_couple = 0.5 * (e_anc + e_nei)
                S_couple = torch.sum(e_couple + 1.0, dim=1, keepdim=True)
                P_couple = (e_couple + 1.0) / S_couple
                conf_deficit = n_clusters / S_couple  # 1 - C_{i, j_m}^v
                conf_couple = 1.0 - conf_deficit

                p_target = torch.clamp(P_couple[:, k:k + 1], min=EPS, max=1.0)
                risk_v = torch.exp(deficit_scale * conf_deficit) * (-torch.log(p_target))
                pref_v = 1.0 / (risk_v + EPS)
                pref_v = pref_v / (torch.sum(pref_v) + EPS)

                mean_conf_v = float(torch.mean(torch.clamp(conf_couple, min=0.05, max=1.0)).item())
                consensus_pref = consensus_pref + mean_conf_v * pref_v.squeeze(1)
                quality_v = (
                    0.5 * torch.clamp(1.0 - deficit_scale * conf_deficit, min=0.0, max=1.0)
                    + 0.5 * p_target
                ).squeeze(1)
                consensus_quality = consensus_quality + mean_conf_v * quality_v
                view_conf_sum += mean_conf_v

            consensus_w = consensus_pref / (torch.sum(consensus_pref) + EPS)
            quality_vec = consensus_quality / max(view_conf_sum, EPS)

            # Sample shared convex simplex weights from Dirichlet(kappa * consensus_w)
            if dirichlet_kappa > 0:
                conc = torch.clamp(dirichlet_kappa * consensus_w, min=1e-3)
                weights_batch = torch.distributions.Dirichlet(conc).sample((cnt,))
            else:
                weights_batch = consensus_w.unsqueeze(0).expand(cnt, -1)

            # Step 4: Cross-view synchronous synthesis in native view spaces
            for v in range(n_views):
                x_syn_v = torch.matmul(weights_batch, X_views[v][nearest_idx])
                X_syn_lists[v].append(x_syn_v)

            Y_syn_list.extend([k] * cnt)
            cluster_raw_qualities.extend(torch.matmul(weights_batch, quality_vec).tolist())

        # Within-cluster reliability normalization clipped to [0.5, 1.5]
        mean_q = sum(cluster_raw_qualities) / max(len(cluster_raw_qualities), 1)
        for q_val in cluster_raw_qualities:
            W_syn_list.append(max(0.5, min(1.5, q_val / (mean_q + EPS))))

    if not Y_syn_list:
        empty_x = [torch.empty((0, xv.shape[1]), dtype=xv.dtype, device=device) for xv in X_views]
        return (
            empty_x,
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
        )

    X_syn = [torch.cat(X_syn_lists[v], dim=0) for v in range(n_views)]
    Y_syn = torch.tensor(Y_syn_list, dtype=torch.long, device=device)
    W_syn = torch.tensor(W_syn_list, dtype=torch.float32, device=device)
    return X_syn, Y_syn, W_syn
