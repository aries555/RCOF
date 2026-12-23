"""Default hyperparameters and dataset presets for RCOF."""


def get_default_config(dataset_name):
    """Return default hyperparameters for RCOF on a given multi-view dataset."""
    common = {
        'seed': 2025,
        'device': 'cuda:0',
        'batch_size': 256,
        'latent_dim': 128,
        'hidden_dims': [256, 256],
        # Stage epochs & optimizer
        'pretrain_epochs': 80,
        'warmup_epochs': 20,
        'finetune_epochs': 60,
        'pretrain_lr': 1e-3,
        'warmup_lr': 1e-3,
        'finetune_lr': 3e-4,
        'weight_decay': 1e-5,
        # Unified 2-parameter objective weights (Eq. 23):
        # L_total = L_REC + lambda1 * (L_INS + L_CLU) + lambda2 * (L_EDL + L_DC + L_ST)
        'lambda1': 1e-3,
        'lambda2': 1e-3,
        'instance_loss': 'cosine',       # 'cosine' (Eq. 4) or 'infonce'
        'temperature_ins': 0.5,
        'temperature_clu': 0.5,
        'annealing_step': 30,
        'warmup_label_smooth': 0.15,
        # Imbalanced split protocol (Eq. 25)
        'imbalance_mode': 'linear',      # 'linear' or 'exp'
        'imbalance_range': (0.1, 1.0),   # (R, 1.0)
        'imbalance_decay': 0.25,
        # Rarity & evidential confidence parameters (Section 3.2)
        'rarity_tau': 0.3,
        'rarity_fusion_alpha': 1.0,
        'kl_relax': 0.5,
        'rarity_dc_beta': 0.5,
        # Cross-view synchronous oversampling parameters (Section 3.3)
        'k_neighbors': 5,
        'core_ratio': 0.80,
        'rarity_eta': 0.5,
        'dirichlet_kappa': 25.0,
        'anchor_temp': 1.0,
        'oversample_ratio': 1.0,
        'max_oversample': None,
        # Preprocessing & Stage 1 initialization
        'norm_mode': 'minmax',           # 'minmax' or 'l2'
        'init_mode': 'kmeans',           # 'kmeans' or 'knn_spectral'
    }

    presets = {
        'handwritten.mat': {
            'hidden_dims': [256, 256],
            'lambda1': 1e-3,
            'lambda2': 1e-3,
        },
        'Scene15.mat': {
            'hidden_dims': [256, 256],
            'lambda1': 1e-3,
            'lambda2': 0.1,
        },
        'Fashion.mat': {
            'hidden_dims': [512, 512],
            'pretrain_epochs': 100,
            'warmup_epochs': 25,
            'finetune_epochs': 60,
            'instance_loss': 'infonce',
            'temperature_ins': 1.0,
            'lambda1': 0.01,
            'lambda2': 0.01,
            'init_mode': 'knn_spectral',
            'max_oversample': 15.0,
        },
        'Hdigit.mat': {
            'hidden_dims': [512, 512],
            'pretrain_epochs': 100,
            'warmup_epochs': 25,
            'finetune_epochs': 60,
            'instance_loss': 'infonce',
            'temperature_ins': 0.5,
            'lambda1': 0.01,
            'lambda2': 1e-3,
            'init_mode': 'knn_spectral',
            'max_oversample': 15.0,
        },
    }

    cfg = dict(common)
    cfg.update(presets.get(dataset_name, {}))
    cfg['dataset'] = dataset_name
    return cfg
