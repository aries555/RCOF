"""End-to-end 3-stage RCOF training and transductive inference pipeline."""

import os
import random

os.environ.setdefault('LOKY_MAX_CPU_COUNT', str(os.cpu_count() or 4))

import numpy as np
from scipy.spatial.distance import cdist
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.cluster._spectral import discretize

from datasets import load_multiview_mat, generate_imbalanced_multiview_data
from models import RCOFModel
from losses import (
    InstanceAlignmentLoss,
    InfoNCEInstanceLoss,
    ClusterContrastiveLoss,
    compute_dynamic_cluster_rarity,
    evidential_digamma_loss,
    evidential_conflict_loss,
    dec_target_distribution,
    weighted_kl_self_training_loss,
)
from oversampling import rarity_confidence_oversampling
from metrics import evaluate_clustering


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str):
    if device_str.startswith('cuda') and not torch.cuda.is_available():
        print(f"CUDA requested ({device_str}) but not available. Falling back to CPU.", flush=True)
        return torch.device('cpu')
    return torch.device(device_str)


def _iter_batches(X_views, batch_size, shuffle=True, extra_tensors=None):
    """Synchronized multi-view mini-batch iterator."""
    n = X_views[0].shape[0]
    device = X_views[0].device
    if shuffle:
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            if len(idx) < 2 and n > 2:
                continue
            xb = [xv[idx] for xv in X_views]
            yield xb if extra_tensors is None else (xb,) + tuple(t[idx] for t in extra_tensors)
    else:
        for start in range(0, n, batch_size):
            end = start + batch_size
            xb = [xv[start:end] for xv in X_views]
            yield xb if extra_tensors is None else (xb,) + tuple(t[start:end] for t in extra_tensors)


@torch.no_grad()
def extract_all_outputs(model, X_views, batch_size=1024):
    """Run model.eval() forward inference across all observations."""
    model.eval()
    n_views = len(X_views)
    zs_norm_all = [[] for _ in range(n_views)]
    evidences_all = [[] for _ in range(n_views)]
    z_fused_all, evidence_a_all, prob_a_all, conf_a_all = [], [], [], []

    for xb in _iter_batches(X_views, batch_size, shuffle=False):
        out = model(xb)
        for v in range(n_views):
            zs_norm_all[v].append(out['zs_norm'][v])
            evidences_all[v].append(out['evidences'][v])
        z_fused_all.append(out['z_fused'])
        evidence_a_all.append(out['evidence_a'])
        prob_a_all.append(out['prob_a'])
        conf_a_all.append(out['confidence_a'])

    return {
        'zs_norm': [torch.cat(zs_norm_all[v], dim=0) for v in range(n_views)],
        'z_fused': torch.cat(z_fused_all, dim=0),
        'evidences': [torch.cat(evidences_all[v], dim=0) for v in range(n_views)],
        'evidence_a': torch.cat(evidence_a_all, dim=0),
        'prob_a': torch.cat(prob_a_all, dim=0),
        'confidence_a': torch.cat(conf_a_all, dim=0),
    }


def _compute_prototype_soft_and_reliability(z_cat, y_init, n_clusters):
    """Compute preliminary Student-t soft memberships and prototype margin reliability scores."""
    centers = np.zeros((n_clusters, z_cat.shape[1]), dtype=np.float32)
    global_mean = np.mean(z_cat, axis=0)
    for k in range(n_clusters):
        mask = (y_init == k)
        centers[k] = np.mean(z_cat[mask], axis=0) if np.any(mask) else global_mean

    dists_sq = cdist(z_cat, centers, metric='sqeuclidean')
    q_soft = 1.0 / (1.0 + dists_sq)
    q_soft = q_soft / (np.sum(q_soft, axis=1, keepdims=True) + 1e-8)

    sorted_d = np.sort(dists_sq, axis=1)
    margin = (sorted_d[:, 1] - sorted_d[:, 0]) / (sorted_d[:, 1] + 1e-8)
    rel_weights = 0.5 + 0.5 * np.clip(margin, 0.0, 1.0)
    return q_soft, rel_weights


def _initial_unsupervised_clusters(zs_norm, n_clusters, seed, init_mode='kmeans'):
    """Obtain preliminary unsupervised clusters from concatenated multi-view embeddings."""
    z_cat_t = torch.cat(zs_norm, dim=1).detach()
    z_cat = z_cat_t.cpu().numpy()

    if init_mode == 'knn_spectral':
        z_l2 = F.normalize(z_cat_t, p=2, dim=1)
        sim = torch.matmul(z_l2, z_l2.t())
        sim.fill_diagonal_(-1e9)
        vals, idxs = torch.topk(sim, k=min(15, z_l2.shape[0] - 1), dim=1)
        W = torch.zeros_like(sim)
        W.scatter_(1, idxs, torch.clamp(vals, min=0.0))
        W = 0.5 * (W + W.t())
        deg_inv_sqrt = W.sum(dim=1).clamp(min=1e-8).pow(-0.5)
        S = W * deg_inv_sqrt.unsqueeze(1) * deg_inv_sqrt.unsqueeze(0)
        S = 0.5 * (S + S.T)
        _, evecs = torch.linalg.eigh(S)
        U = evecs[:, -n_clusters:].cpu().numpy()
        y_init = discretize(U, random_state=seed)
    else:
        y_init = KMeans(n_clusters=n_clusters, n_init=20, random_state=seed).fit_predict(z_cat)

    q_soft, rel_weights = _compute_prototype_soft_and_reliability(z_cat, y_init, n_clusters)
    return y_init, q_soft, rel_weights


def run_rcof(config, data_dir=None, verbose=True):
    """
    Execute the complete 3-stage RCOF framework (Algorithm 1):
      Stage 1: Unbiased multi-view pre-training & rarity/confidence evidential warm-up
      Stage 2: Rarity- and confidence-guided cross-view synchronous oversampling
      Stage 3: Phase A balanced joint training & Phase B transductive forward inference
    """
    seed = config['seed']
    setup_seed(seed)
    device = resolve_device(config.get('device', 'cuda:0'))

    # Load dataset and construct strictly view-aligned imbalanced multi-view split
    X_raw, y_raw, meta = load_multiview_mat(
        config['dataset'],
        data_dir=data_dir,
        norm_mode=config.get('norm_mode', 'minmax'),
    )
    imb_X_np, imb_y_np = generate_imbalanced_multiview_data(
        X_raw,
        y_raw,
        seed=seed,
        mode=config['imbalance_mode'],
        imbalance_range=config['imbalance_range'],
        decay_rate=config['imbalance_decay'],
        order='ascending',
        min_samples_per_class=2,
    )

    n_views = meta['n_views']
    n_clusters = meta['n_clusters']
    in_dims = meta['in_dims']
    true_counts = np.sort(np.bincount(imb_y_np, minlength=n_clusters))

    if verbose:
        print(
            f"Dataset: {config['dataset']} | views={n_views}, K={n_clusters}, "
            f"R={config['imbalance_range'][0]:g}, N={len(imb_y_np)} "
            f"(min={true_counts.min()}, max={true_counts.max()})",
            flush=True,
        )

    X_real = [torch.as_tensor(xv, dtype=torch.float32, device=device) for xv in imb_X_np]

    model = RCOFModel(
        in_dims=in_dims,
        latent_dim=config['latent_dim'],
        hidden_dims=config['hidden_dims'],
        n_clusters=n_clusters,
        rarity_fusion_alpha=config['rarity_fusion_alpha'],
    ).to(device)

    if config.get('instance_loss', 'cosine') == 'infonce':
        ins_criterion = InfoNCEInstanceLoss(temperature=config.get('temperature_ins', 0.5)).to(device)
    else:
        ins_criterion = InstanceAlignmentLoss().to(device)
    clu_criterion = ClusterContrastiveLoss(n_clusters, temperature=config['temperature_clu']).to(device)

    n_pairs = max(n_views * (n_views - 1) // 2, 1)
    lam1 = float(config['lambda1'])
    lam2 = float(config['lambda2'])

    # =========================================================================
    # STAGE 1 (Part A): Unbiased Multi-View Representation Pre-Training
    # =========================================================================
    if verbose:
        print("---------- Stage 1: Unbiased Pre-Training & Evidential Fusion ----------", flush=True)
    opt_pre = torch.optim.Adam(
        list(model.encoders.parameters()) + list(model.decoders.parameters()),
        lr=config['pretrain_lr'],
        weight_decay=config['weight_decay'],
    )
    for epoch in range(1, config['pretrain_epochs'] + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for xb in _iter_batches(X_real, config['batch_size'], shuffle=True):
            zs, zs_norm = model.encode_views(xb)
            rxs = [model.decoders[v](zs[v]) for v in range(n_views)]

            rec_loss = sum(F.mse_loss(rxs[v], xb[v]) for v in range(n_views)) / n_views
            ins_loss = sum(
                ins_criterion(zs_norm[i], zs_norm[j])
                for i in range(n_views) for j in range(i + 1, n_views)
            ) / n_pairs
            loss = rec_loss + lam1 * ins_loss

            opt_pre.zero_grad()
            loss.backward()
            opt_pre.step()
            total_loss += loss.item()
            n_batches += 1

        if verbose and (epoch == 1 or epoch % 40 == 0 or epoch == config['pretrain_epochs']):
            print(f"Pre-train Epoch {epoch:3d}/{config['pretrain_epochs']} | loss={total_loss / max(n_batches, 1):.4f}", flush=True)

    stage1_out = extract_all_outputs(model, X_real)
    y_init_np, q_init_np, rel_init_np = _initial_unsupervised_clusters(
        stage1_out['zs_norm'], n_clusters, seed, init_mode=config.get('init_mode', 'kmeans')
    )
    stage1_metrics = evaluate_clustering(imb_y_np, y_init_np)

    y_init_t = torch.as_tensor(y_init_np, dtype=torch.long, device=device)
    q_init_t = torch.as_tensor(q_init_np, dtype=torch.float32, device=device)
    rel_init_t = torch.as_tensor(rel_init_np, dtype=torch.float32, device=device)

    cluster_rarity, cluster_weights = compute_dynamic_cluster_rarity(q_init_t, tau=config['rarity_tau'])
    model.set_cluster_rarity(cluster_rarity)

    # =========================================================================
    # STAGE 1 (Part B): Rarity-Relaxed Evidential Head Warm-Up & Fusion
    # =========================================================================
    opt_warm = torch.optim.Adam(
        model.cluster_heads.parameters(),
        lr=config['warmup_lr'],
        weight_decay=config['weight_decay'],
    )
    eps_smooth = config.get('warmup_label_smooth', 0.15)
    for epoch in range(1, config['warmup_epochs'] + 1):
        model.train()
        for xb, yb, rb in _iter_batches(X_real, config['batch_size'], shuffle=True, extra_tensors=(y_init_t, rel_init_t)):
            with torch.no_grad():
                zs, _ = model.encode_views(xb)
            evidences = [model.cluster_heads[v](zs[v]) for v in range(n_views)]
            fused = model.fuse_opinions(evidences)

            y_onehot = F.one_hot(yb, n_clusters).float()
            y_target = (1.0 - eps_smooth) * y_onehot + eps_smooth / n_clusters

            sample_rarity = cluster_rarity[yb]
            edl_w = cluster_weights[yb] * rb
            dc_w = (1.0 + config['rarity_dc_beta'] * sample_rarity) * rb

            edl_loss = evidential_digamma_loss(
                fused['evidence_a'] + 1.0, y_target, epoch, n_clusters, config['annealing_step'],
                sample_rarity=sample_rarity, sample_weights=edl_w, kl_relax=config['kl_relax'],
            )
            for v in range(n_views):
                edl_loss = edl_loss + evidential_digamma_loss(
                    evidences[v] + 1.0, y_target, epoch, n_clusters, config['annealing_step'],
                    sample_rarity=sample_rarity, sample_weights=edl_w, kl_relax=config['kl_relax'],
                )
            edl_loss = edl_loss / (n_views + 1)
            dc_loss = evidential_conflict_loss(evidences, sample_weights=dc_w)

            loss = lam2 * (edl_loss + dc_loss)
            opt_warm.zero_grad()
            loss.backward()
            opt_warm.step()

    warm_out = extract_all_outputs(model, X_real)
    pseudo_labels = warm_out['prob_a'].argmax(dim=1)
    warm_metrics = evaluate_clustering(imb_y_np, pseudo_labels.cpu().numpy())
    if verbose:
        print(
            f"[Stage 1 Fused] ACC={warm_metrics['ACC']*100:.2f}% | "
            f"NMI={warm_metrics['NMI']*100:.2f}% | PUR={warm_metrics['PUR']*100:.2f}%",
            flush=True,
        )

    cluster_rarity, _ = compute_dynamic_cluster_rarity(warm_out['prob_a'], tau=config['rarity_tau'])
    model.set_cluster_rarity(cluster_rarity)

    # =========================================================================
    # STAGE 2: Rarity- and Confidence-Guided Cross-View Synchronous Oversampling
    # =========================================================================
    if verbose:
        print("---------- Stage 2: Cross-View Synchronous Oversampling ----------", flush=True)
    X_syn, Y_syn, W_syn = rarity_confidence_oversampling(
        X_views=X_real,
        pseudo_labels=pseudo_labels,
        z_fused=warm_out['z_fused'],
        evidences=warm_out['evidences'],
        evidence_a=warm_out['evidence_a'],
        prob_a=warm_out['prob_a'],
        cluster_rarity=cluster_rarity,
        n_clusters=n_clusters,
        k_neighbors=config['k_neighbors'],
        core_ratio=config['core_ratio'],
        rarity_eta=config['rarity_eta'],
        dirichlet_kappa=config['dirichlet_kappa'],
        anchor_temp=config['anchor_temp'],
        oversample_ratio=config.get('oversample_ratio', 1.0),
        max_oversample=config.get('max_oversample', None),
    )

    real_weights = torch.ones((len(imb_y_np),), dtype=torch.float32, device=device)
    X_aug = [torch.cat((X_real[v], X_syn[v]), dim=0).detach() for v in range(n_views)]
    W_aug = torch.cat((real_weights, W_syn), dim=0).detach()
    pseudo_aug = torch.cat((pseudo_labels, Y_syn), dim=0).detach()

    if verbose:
        before_cnt = np.sort(np.bincount(pseudo_labels.cpu().numpy(), minlength=n_clusters))
        after_cnt = np.sort(np.bincount(pseudo_aug.cpu().numpy(), minlength=n_clusters))
        print(
            f"Synthesized {len(Y_syn)} multi-view instances | "
            f"pseudo-cluster min/max: {before_cnt.min()}/{before_cnt.max()} -> {after_cnt.min()}/{after_cnt.max()}",
            flush=True,
        )

    # =========================================================================
    # STAGE 3 (Phase A): Balanced Joint Training
    # =========================================================================
    if verbose:
        print("---------- Stage 3: Balanced Joint Training & Inference ----------", flush=True)
    opt_ft = torch.optim.Adam(
        model.parameters(),
        lr=config['finetune_lr'],
        weight_decay=config['weight_decay'],
    )
    for epoch in range(1, config['finetune_epochs'] + 1):
        if epoch == 1 or epoch % 5 == 0:
            aug_out = extract_all_outputs(model, X_aug)
            target_q_all = dec_target_distribution(aug_out['prob_a'])

        model.train()
        total_loss = 0.0
        n_batches = 0
        for xb, wb, qb, yb in _iter_batches(
            X_aug, config['batch_size'], shuffle=True, extra_tensors=(W_aug, target_q_all, pseudo_aug)
        ):
            out = model(xb)
            rec_loss = sum(F.mse_loss(out['rxs'][v], xb[v]) for v in range(n_views)) / n_views

            ins_loss = 0.0
            clu_loss = 0.0
            for i in range(n_views):
                for j in range(i + 1, n_views):
                    ins_loss = ins_loss + ins_criterion(out['zs_norm'][i], out['zs_norm'][j])
                    clu_loss = clu_loss + clu_criterion(
                        out['view_beliefs'][i], out['view_beliefs'][j], use_entropy_reg=True
                    )
            ins_loss = ins_loss / n_pairs
            clu_loss = clu_loss / n_pairs

            sample_rarity = cluster_rarity[yb]
            dc_w = (1.0 + config['rarity_dc_beta'] * sample_rarity) * wb
            q_hard_onehot = F.one_hot(qb.argmax(dim=1), n_clusters).float()

            edl_loss = evidential_digamma_loss(
                out['evidence_a'] + 1.0, q_hard_onehot, epoch, n_clusters, config['annealing_step'],
                sample_rarity=sample_rarity, sample_weights=wb, kl_relax=config['kl_relax'] * 0.5,
            )
            for v in range(n_views):
                edl_loss = edl_loss + evidential_digamma_loss(
                    out['evidences'][v] + 1.0, q_hard_onehot, epoch, n_clusters, config['annealing_step'],
                    sample_rarity=sample_rarity, sample_weights=wb, kl_relax=config['kl_relax'] * 0.5,
                )
            edl_loss = edl_loss / (n_views + 1)

            st_loss = weighted_kl_self_training_loss(out['prob_a'], qb, sample_weights=wb)
            dc_loss = evidential_conflict_loss(out['evidences'], sample_weights=dc_w)

            # Unified objective (Eq. 23)
            loss = rec_loss + lam1 * (ins_loss + clu_loss) + lam2 * (edl_loss + dc_loss + st_loss)

            opt_ft.zero_grad()
            loss.backward()
            opt_ft.step()
            total_loss += loss.item()
            n_batches += 1

        if verbose and (epoch == 1 or epoch % 20 == 0 or epoch == config['finetune_epochs']):
            cur_out = extract_all_outputs(model, X_real)
            cur_pred = cur_out['prob_a'].argmax(dim=1).cpu().numpy()
            cur_m = evaluate_clustering(imb_y_np, cur_pred)
            print(
                f"Joint Epoch {epoch:3d}/{config['finetune_epochs']} | loss={total_loss / max(n_batches, 1):.4f} | "
                f"ACC={cur_m['ACC']*100:.2f}% NMI={cur_m['NMI']*100:.2f}% PUR={cur_m['PUR']*100:.2f}%",
                flush=True,
            )

    # =========================================================================
    # STAGE 3 (Phase B): Strict Transductive Forward Inference (Real Data Only)
    # =========================================================================
    final_out = extract_all_outputs(model, X_real)
    final_pred = final_out['prob_a'].argmax(dim=1).cpu().numpy()
    final_metrics = evaluate_clustering(imb_y_np, final_pred)

    if verbose:
        print(
            f"[FINAL RCOF] ACC={final_metrics['ACC']*100:.2f}% | NMI={final_metrics['NMI']*100:.2f}% | "
            f"PUR={final_metrics['PUR']*100:.2f}% | ARI={final_metrics['ARI']*100:.2f}% | "
            f"MacroF1={final_metrics['MacroF1']*100:.2f}% | BalAcc={final_metrics['BalAcc']*100:.2f}%",
            flush=True,
        )

    return {
        'dataset': config['dataset'],
        'stage1': stage1_metrics,
        'warmup': warm_metrics,
        'final': final_metrics,
        'num_real': len(imb_y_np),
        'num_syn': int(len(Y_syn)),
        'y_true': imb_y_np,
        'y_pred': final_pred,
    }
