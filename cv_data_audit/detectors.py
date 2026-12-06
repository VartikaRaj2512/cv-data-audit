import cv2, numpy as np
from PIL import Image
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from typing import List, Dict, Any
from .scanner import ImageRecord

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def compute_dhash(img_gray, hash_size=8):
    resized = cv2.resize(img_gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])

def hamming_distance(h1, h2):
    return bin(h1 ^ h2).count("1")

def find_cross_split_duplicates(entries: List[tuple], max_dist: int = 4) -> List[Dict[str, Any]]:
    """Find cross-split dHash duplicates using vectorized NumPy XOR + popcount."""
    valid = [(ident, split, compute_dhash(img_gray)) for ident, split, img_gray in entries if img_gray is not None]
    n = len(valid)
    if n < 2:
        return []

    idents = [item[0] for item in valid]
    splits = np.array([item[1] for item in valid])
    hash_arr = np.array([item[2] for item in valid], dtype=np.uint64)

    leaks = []
    chunk_size = 256
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        c_len = end - start
        m_len = n - start
        xor = np.bitwise_xor(hash_arr[start:end, None], hash_arr[None, start:n])
        dists = _POPCOUNT_LUT[xor.view(np.uint8)].reshape(c_len, m_len, 8).sum(axis=2, dtype=np.uint8)

        row_idx = np.arange(start, end)[:, None]
        col_idx = np.arange(start, n)[None, :]
        mask = (col_idx > row_idx) & (splits[start:end, None] != splits[None, start:n]) & (dists <= max_dist)

        ri, rj = np.nonzero(mask)
        for a_rel, b_rel in zip(ri.tolist(), rj.tolist()):
            i = start + a_rel
            j = start + b_rel
            leaks.append({
                "file_a": str(idents[i]),
                "split_a": str(splits[i]),
                "file_b": str(idents[j]),
                "split_b": str(splits[j]),
                "distance": int(dists[a_rel, b_rel]),
            })
    return leaks

def detect_cross_split_duplicates(records: List[ImageRecord], max_dist: int = 4) -> List[Dict[str, Any]]:
    entries = [(rec.path, rec.split, cv2.imread(str(rec.path), cv2.IMREAD_GRAYSCALE)) for rec in records]
    return find_cross_split_duplicates(entries, max_dist=max_dist)

def extract_border_features(img: np.ndarray, border_pct: float = 0.05) -> List[float]:
    """Extract 16-bin per-channel histograms from the outer border region of an image."""
    img = cv2.resize(img, (128, 128))
    h, w, _ = img.shape
    bh, bw = max(1, int(h * border_pct)), max(1, int(w * border_pct))
    border_pixels = np.vstack([
        img[:bh, :].reshape(-1, 3),
        img[-bh:, :].reshape(-1, 3),
        img[bh:-bh, :bw].reshape(-1, 3),
        img[bh:-bh, -bw:].reshape(-1, 3),
    ])
    return [val for c in range(3) for val in np.histogram(border_pixels[:, c], bins=16, range=(0, 256), density=True)[0]]

def evaluate_border_shortcut(X_border: List[List[float]], y: List[Any]) -> Dict[str, Any]:
    """Run cross-validated Logistic Regression on border histogram features."""
    X_arr, y_arr = np.array(X_border), np.array(y)
    if len(y_arr) == 0:
        return {"status": "skipped", "reason": "Insufficient samples per class"}
    unique_classes, counts = np.unique(y_arr, return_counts=True)
    if len(unique_classes) < 2 or min(counts) < 5:
        return {"status": "skipped", "reason": "Insufficient samples per class"}
    baseline_acc = float(max(counts)) / len(y_arr)
    border_acc = float(np.mean(cross_val_score(LogisticRegression(max_iter=500), X_arr, y_arr, cv=min(5, min(counts)))))
    return {"status": "ok", "baseline_accuracy": round(baseline_acc * 100, 2), "border_only_accuracy": round(border_acc * 100, 2), "leak_severity": "HIGH" if (border_acc - baseline_acc) > 0.15 else "LOW"}

def detect_border_shortcut(records: List[ImageRecord], border_pct: float = 0.05) -> Dict[str, Any]:
    X_border, y = [], []
    for rec in records:
        img = cv2.imread(str(rec.path))
        if img is None:
            continue
        X_border.append(extract_border_features(img, border_pct=border_pct))
        y.append(rec.label)
    return evaluate_border_shortcut(X_border, y)

def evaluate_metadata_leaks(dim_by_class: Dict[Any, set], camera_by_class: Dict[Any, set]) -> List[str]:
    """Detect disjoint image resolution or EXIF camera distributions across classes."""
    warnings = []
    if len(dim_by_class) >= 2 and not set.intersection(*(dim_by_class[c] for c in dim_by_class)):
        warnings.append("Disjoint image resolutions detected: Every class has unique (W, H) dimensions!")
    if len(camera_by_class) >= 2 and not set.intersection(*(camera_by_class[c] for c in camera_by_class)):
        warnings.append("EXIF Camera Model leak: Different classes were shot on completely different cameras!")
    return warnings

def detect_metadata_leaks(records: List[ImageRecord]) -> List[str]:
    dim_by_class, camera_by_class = defaultdict(set), defaultdict(set)
    for rec in records:
        try:
            with Image.open(rec.path) as im:
                dim_by_class[rec.label].add(im.size)
                exif = im.getexif()
                if exif and exif.get(272):
                    camera_by_class[rec.label].add(str(exif.get(272)).strip())
        except Exception:
            continue
    return evaluate_metadata_leaks(dim_by_class, camera_by_class)
