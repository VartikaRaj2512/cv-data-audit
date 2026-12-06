import cv2, numpy as np
from PIL import Image
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from typing import List, Dict, Any
from .scanner import ImageRecord

def compute_dhash(img_gray, hash_size=8):
    resized = cv2.resize(img_gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])

def hamming_distance(h1, h2):
    return bin(h1 ^ h2).count("1")

def detect_cross_split_duplicates(records: List[ImageRecord], max_dist: int = 4) -> List[Dict[str, Any]]:
    hashes = [(rec, compute_dhash(cv2.imread(str(rec.path), cv2.IMREAD_GRAYSCALE))) for rec in records if cv2.imread(str(rec.path), cv2.IMREAD_GRAYSCALE) is not None]
    leaks = []
    for i in range(len(hashes)):
        rec_a, h_a = hashes[i]
        for j in range(i + 1, len(hashes)):
            rec_b, h_b = hashes[j]
            if rec_a.split != rec_b.split:
                dist = hamming_distance(h_a, h_b)
                if dist <= max_dist:
                    leaks.append({"file_a": str(rec_a.path), "split_a": rec_a.split, "file_b": str(rec_b.path), "split_b": rec_b.split, "distance": dist})
    return leaks

def detect_border_shortcut(records: List[ImageRecord], border_pct: float = 0.05) -> Dict[str, Any]:
    X_border, y = [], []
    for rec in records:
        img = cv2.imread(str(rec.path))
        if img is None: continue
        img = cv2.resize(img, (128, 128))
        h, w, _ = img.shape
        bh, bw = max(1, int(h * border_pct)), max(1, int(w * border_pct))
        border_pixels = np.vstack([img[:bh, :].reshape(-1, 3), img[-bh:, :].reshape(-1, 3), img[bh:-bh, :bw].reshape(-1, 3), img[bh:-bh, -bw:].reshape(-1, 3)])
        hist_features = [val for c in range(3) for val in np.histogram(border_pixels[:, c], bins=16, range=(0, 256), density=True)[0]]
        X_border.append(hist_features)
        y.append(rec.label)
    X_border, y = np.array(X_border), np.array(y)
    unique_classes, counts = np.unique(y, return_counts=True)
    if len(unique_classes) < 2 or min(counts) < 5:
        return {"status": "skipped", "reason": "Insufficient samples per class"}
    baseline_acc = max(counts) / len(y)
    border_acc = float(np.mean(cross_val_score(LogisticRegression(max_iter=500), X_border, y, cv=min(5, min(counts)))))
    return {"status": "ok", "baseline_accuracy": round(baseline_acc * 100, 2), "border_only_accuracy": round(border_acc * 100, 2), "leak_severity": "HIGH" if (border_acc - baseline_acc) > 0.15 else "LOW"}

def detect_metadata_leaks(records: List[ImageRecord]) -> List[str]:
    dim_by_class, camera_by_class = defaultdict(set), defaultdict(set)
    for rec in records:
        try:
            with Image.open(rec.path) as im:
                dim_by_class[rec.label].add(im.size)
                exif = im.getexif()
                if exif and exif.get(272): camera_by_class[rec.label].add(str(exif.get(272)).strip())
        except Exception: continue
    warnings = []
    if len(dim_by_class) >= 2 and not set.intersection(*(dim_by_class[c] for c in dim_by_class)):
        warnings.append("Disjoint image resolutions detected: Every class has unique (W, H) dimensions!")
    if len(camera_by_class) >= 2 and not set.intersection(*(camera_by_class[c] for c in camera_by_class)):
        warnings.append("EXIF Camera Model leak: Different classes were shot on completely different cameras!")
    return warnings
