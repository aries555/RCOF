"""Multi-view dataset loading and view-synchronized imbalanced split generation."""

from collections import Counter
from pathlib import Path
import re
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from sklearn.preprocessing import MinMaxScaler, normalize


def _load_v73_mat(mat_path):
    """Load MATLAB v7.3 (HDF5) multi-view .mat files via h5py."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            f"{mat_path.name} is a MATLAB v7.3 (HDF5) file; please install h5py."
        ) from exc

    with h5py.File(mat_path, 'r', locking=False) as hf:
        keys = list(hf.keys())
        label_key = None
        for cand in ('Y', 'y', 'gt', 'gnd', 'label', 'labels', 'truelabel'):
            if cand in hf:
                label_key = cand
                break
        if label_key is None:
            raise KeyError(f"No label key found in v7.3 {mat_path}. Keys: {keys}")

        y_obj = hf[label_key]
        if y_obj.dtype == h5py.ref_dtype or y_obj.dtype == object:
            first_ref = np.array(y_obj).reshape(-1)[0]
            raw_y = np.array(hf[first_ref])
        else:
            raw_y = np.array(y_obj)
        raw_y = np.squeeze(raw_y).astype(np.int64)
        _, labels = np.unique(raw_y, return_inverse=True)
        labels = labels.astype(np.int64)
        n_samples = len(labels)
        n_clusters = int(len(np.unique(labels)))

        raw_views = []
        data_key = 'X' if 'X' in hf else ('data' if 'data' in hf else None)
        if data_key is not None:
            refs = np.array(hf[data_key]).reshape(-1)
            for ref in refs:
                raw_views.append(np.array(hf[ref], dtype=np.float32))
        else:
            x_indexed = sorted(
                [k for k in keys if re.fullmatch(r'X\d+', k)],
                key=lambda s: int(s[1:]),
            )
            if not x_indexed:
                raise KeyError(f"No view data key found in v7.3 {mat_path}. Keys: {keys}")
            for k in x_indexed:
                raw_views.append(np.array(hf[k], dtype=np.float32))

    return raw_views, labels, n_samples, n_clusters


def load_multiview_mat(dataset_name, data_dir=None, norm_mode='minmax'):
    """
    Load a multi-view .mat dataset with automatic format detection:
      - Supports MATLAB v5 (scipy.io) and v7.3 HDF5 (h5py)
      - Supports cell-array keys ('X', 'data') and per-view keys ('X1', 'X2', ...)
      - Handles sparse matrices and transposed view orientations
      - Remaps arbitrary class labels to contiguous integers 0..K-1
      - Applies per-view 'minmax' scaling (default) or per-sample 'l2' normalization
    """
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent / 'data'
    else:
        data_dir = Path(data_dir)

    mat_path = data_dir / dataset_name
    if not mat_path.exists():
        raise FileNotFoundError(f"Dataset not found: {mat_path}")

    try:
        mat = sio.loadmat(mat_path)
    except NotImplementedError:
        raw_views, labels, n_samples, n_clusters = _load_v73_mat(mat_path)
    else:
        label_key = None
        for cand in ('Y', 'y', 'gt', 'gnd', 'label', 'labels', 'truelabel'):
            if cand in mat:
                label_key = cand
                break
        if label_key is None:
            raise KeyError(f"No label key found in {mat_path}. Keys: {list(mat.keys())}")

        raw_y = mat[label_key]
        if isinstance(raw_y, np.ndarray) and raw_y.dtype == object:
            raw_y = raw_y.reshape(-1)[0]
        raw_y = np.squeeze(raw_y).astype(np.int64)
        _, labels = np.unique(raw_y, return_inverse=True)
        labels = labels.astype(np.int64)
        n_samples = len(labels)
        n_clusters = int(len(np.unique(labels)))

        data_key = 'X' if 'X' in mat else ('data' if 'data' in mat else None)
        if data_key is not None:
            raw_views = list(mat[data_key].reshape(-1))
        else:
            x_indexed = sorted(
                [k for k in mat.keys() if re.fullmatch(r'X\d+', k)],
                key=lambda s: int(s[1:]),
            )
            if not x_indexed:
                raise KeyError(f"No view data key found in {mat_path}. Keys: {list(mat.keys())}")
            raw_views = [mat[k] for k in x_indexed]

    X_list = []
    for xv in raw_views:
        arr = xv.toarray().astype(np.float32) if sp.issparse(xv) else np.asarray(xv, dtype=np.float32)
        if arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        elif arr.ndim == 1:
            arr = arr.reshape(n_samples, -1)
        if arr.shape[0] != n_samples and arr.shape[1] == n_samples:
            arr = arr.T
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if norm_mode == 'l2':
            arr = normalize(arr, norm='l2').astype(np.float32)
        else:
            scaler = MinMaxScaler((0.0, 1.0))
            arr = scaler.fit_transform(arr)
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
        X_list.append(arr)

    return X_list, labels, {
        'n_samples': n_samples,
        'n_views': len(X_list),
        'n_clusters': n_clusters,
        'in_dims': [xv.shape[1] for xv in X_list],
    }


def generate_imbalanced_multiview_data(
    X_list,
    labels,
    seed=2025,
    mode='linear',
    imbalance_range=(0.1, 1.0),
    decay_rate=0.25,
    order='ascending',
    min_samples_per_class=2,
):
    """
    Construct a strictly view-aligned class-imbalanced multi-view dataset.
    Sample indices are drawn once per class and applied identically across all views,
    followed by a synchronized random permutation.
    """
    rng = np.random.RandomState(seed)
    class_counts = Counter(labels.tolist())

    if order == 'ascending':
        sorted_items = sorted(class_counts.items(), key=lambda item: (item[1], item[0]))
    elif order == 'random':
        items = list(class_counts.items())
        perm = rng.permutation(len(items))
        sorted_items = [items[i] for i in perm]
    else:
        sorted_items = sorted(class_counts.items(), key=lambda item: item[0])

    n_classes = len(sorted_items)
    if mode == 'linear':
        factors = np.linspace(imbalance_range[0], imbalance_range[1], n_classes)
    elif mode == 'exp':
        factors = np.exp(-decay_rate * np.arange(n_classes))[::-1]
    else:
        raise ValueError(f"Unknown imbalance mode: {mode}")

    selected_indices = []
    for idx_in_order, (cls_label, count) in enumerate(sorted_items):
        cls_indices = np.where(labels == cls_label)[0]
        target_n = int(round(count * float(factors[idx_in_order])))
        target_n = max(min(min_samples_per_class, count), min(target_n, count))
        chosen = rng.choice(cls_indices, size=target_n, replace=False)
        selected_indices.append(chosen)

    selected_indices = np.concatenate(selected_indices, axis=0)
    shuffle_order = rng.permutation(len(selected_indices))
    selected_indices = selected_indices[shuffle_order]

    imb_X = [xv[selected_indices].copy() for xv in X_list]
    imb_y = labels[selected_indices].copy()
    return imb_X, imb_y
