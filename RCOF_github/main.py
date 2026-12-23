"""Command-line interface for running RCOF on imbalanced multi-view datasets."""

import argparse
import csv
from pathlib import Path

from config import get_default_config
from train import run_rcof


def discover_datasets(data_dir):
    return sorted(f.name for f in Path(data_dir).glob('*.mat'))


def parse_args():
    parser = argparse.ArgumentParser(
        description='RCOF: A Rarity- and Confidence-Guided Oversampling Framework for Imbalanced Multi-View Clustering'
    )
    parser.add_argument('--dataset', type=str, default='handwritten.mat',
                        help='Dataset .mat filename under ./data/ or "all" [default: handwritten.mat]')
    parser.add_argument('--data-dir', type=str, default=None,
                        help='Optional custom directory containing .mat files')
    parser.add_argument('--imbalance-ratio', type=float, default=0.1,
                        help='Imbalance ratio R = n_min / n_max in (0, 1] [default: 0.1]')
    parser.add_argument('--imbalance-mode', type=str, default='linear', choices=['linear', 'exp'],
                        help='Imbalance generation schedule [default: linear]')
    parser.add_argument('--seed', type=int, default=2025, help='Random seed [default: 2025]')
    parser.add_argument('--device', type=str, default='cuda:0', help='Compute device [default: cuda:0]')

    # Core trade-off & oversampling hyperparameters
    parser.add_argument('--lambda1', type=float, default=None,
                        help='Cross-view consistency weight lambda_1 (Eq. 23)')
    parser.add_argument('--lambda2', type=float, default=None,
                        help='Evidential calibration & self-training weight lambda_2 (Eq. 23)')
    parser.add_argument('--k-neighbors', type=int, default=None,
                        help='Core neighborhood size k_nn [default: 5]')
    parser.add_argument('--dirichlet-kappa', type=float, default=None,
                        help='Dirichlet concentration parameter kappa [default: 25.0]')
    parser.add_argument('--core-ratio', type=float, default=None,
                        help='Core set retention ratio rho_c [default: 0.80]')
    parser.add_argument('--rarity-tau', type=float, default=None,
                        help='Cluster rarity smoothing exponent tau [default: 0.3]')
    parser.add_argument('--kl-relax', type=float, default=None,
                        help='Rarity KL relaxation coefficient gamma [default: 0.5]')
    parser.add_argument('--rarity-eta', type=float, default=None,
                        help='Rarity-modulated risk attenuation factor eta [default: 0.5]')
    parser.add_argument('--oversample-ratio', type=float, default=None,
                        help='Oversampling rebalancing intensity in [0.0, 1.0] [default: 1.0]')

    # Training schedule overrides
    parser.add_argument('--pretrain-epochs', type=int, default=None, help='Override Stage 1 pre-training epochs')
    parser.add_argument('--warmup-epochs', type=int, default=None, help='Override Stage 1 evidential warm-up epochs')
    parser.add_argument('--finetune-epochs', type=int, default=None, help='Override Stage 3 joint training epochs')
    parser.add_argument('--save-csv', type=str, default=None,
                        help='Optional output path to save clustering metrics as CSV')
    return parser.parse_args()


def main():
    args = parse_args()
    project_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir) if args.data_dir else (project_dir / 'data')

    datasets = discover_datasets(data_dir) if args.dataset.lower() == 'all' else [args.dataset]
    if not datasets:
        raise RuntimeError(f"No .mat datasets found in {data_dir}. Please place benchmark .mat files in ./data/.")

    results = []
    for ds in datasets:
        cfg = get_default_config(ds)
        cfg['seed'] = args.seed
        cfg['device'] = args.device
        cfg['imbalance_mode'] = args.imbalance_mode
        cfg['imbalance_range'] = (float(args.imbalance_ratio), 1.0)

        for key in (
            'lambda1', 'lambda2', 'k_neighbors', 'dirichlet_kappa', 'core_ratio',
            'rarity_tau', 'kl_relax', 'rarity_eta', 'oversample_ratio',
            'pretrain_epochs', 'warmup_epochs', 'finetune_epochs',
        ):
            val = getattr(args, key)
            if val is not None:
                cfg[key] = val

        print("\n" + "=" * 78)
        res = run_rcof(cfg, data_dir=data_dir, verbose=True)
        results.append((ds, cfg['imbalance_range'][0], res['final']))

    print("\n" + "=" * 92)
    print(f"{'Dataset':<20}{'R':<8}{'ACC (%)':<11}{'NMI (%)':<11}{'PUR (%)':<11}{'ARI (%)':<11}{'MacroF1':<10}{'BalAcc':<10}")
    print("-" * 92)
    for ds, r, m in results:
        print(
            f"{ds:<20}{r:<8g}"
            f"{m['ACC']*100:<11.2f}{m['NMI']*100:<11.2f}{m['PUR']*100:<11.2f}"
            f"{m['ARI']*100:<11.2f}{m['MacroF1']*100:<10.2f}{m['BalAcc']*100:<10.2f}"
        )
    print("=" * 92)

    if args.save_csv:
        csv_path = Path(args.save_csv)
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['dataset', 'R', 'ACC', 'NMI', 'PUR', 'ARI', 'MacroF1', 'BalAcc'])
            for ds, r, m in results:
                writer.writerow([
                    ds, f"{r:g}",
                    f"{m['ACC']*100:.2f}", f"{m['NMI']*100:.2f}", f"{m['PUR']*100:.2f}",
                    f"{m['ARI']*100:.2f}", f"{m['MacroF1']*100:.2f}", f"{m['BalAcc']*100:.2f}",
                ])
        print(f"Saved results to: {csv_path}")


if __name__ == '__main__':
    main()
