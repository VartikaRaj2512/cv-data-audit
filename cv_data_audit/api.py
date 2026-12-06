from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .detectors import (
    evaluate_border_shortcut,
    evaluate_metadata_leaks,
    extract_border_features,
    find_cross_split_duplicates,
)
from .reporter import generate_html_report

console = Console()


def _to_uint8_array(arr: np.ndarray) -> np.ndarray:
    """Normalize numeric array image values into uint8 [0, 255]."""
    if np.issubdtype(arr.dtype, np.floating):
        if arr.size == 0:
            return arr.astype(np.uint8)
        amin, amax = float(arr.min()), float(arr.max())
        if amin >= 0.0 and amax <= 1.0:
            return np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        if amin >= 0.0 and amax <= 255.0:
            return np.clip(arr, 0, 255).astype(np.uint8)
        if amax > amin:
            return np.clip((arr - amin) / (amax - amin) * 255.0, 0, 255).astype(np.uint8)
        return np.zeros_like(arr, dtype=np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _extract_image_and_meta(raw_img: Any) -> Tuple[np.ndarray, Tuple[int, int], Optional[str]]:
    """Convert a PIL Image, NumPy array, or CHW/HWC tensor into BGR uint8, (W, H), and EXIF camera."""
    if isinstance(raw_img, Image.Image):
        size = raw_img.size
        camera = None
        try:
            exif = raw_img.getexif()
            if exif and exif.get(272):
                camera = str(exif.get(272)).strip()
        except Exception:
            camera = None
        rgb = np.asarray(raw_img.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), size, camera

    arr = raw_img
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "numpy"):
        arr = arr.numpy()
    arr = np.asarray(arr)

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3:
        # Convert CHW tensors/arrays to HWC when channel axis is first.
        if arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.shape[2] != 3:
            raise ValueError(f"Unsupported image channel count: {arr.shape}")
    else:
        raise ValueError(f"Unsupported image dimensions: {arr.shape}")

    arr_u8 = _to_uint8_array(arr)
    size = (int(arr_u8.shape[1]), int(arr_u8.shape[0]))
    return cv2.cvtColor(arr_u8, cv2.COLOR_RGB2BGR), size, None


def _unpack_sample(sample: Any) -> Tuple[Any, str]:
    """Extract (image, label_str) from a dict row or (image, label) tuple/list."""
    if isinstance(sample, dict):
        if "image" in sample:
            raw_img = sample["image"]
        elif "img" in sample:
            raw_img = sample["img"]
        else:
            raise KeyError("Dataset dict item must contain an 'image' key.")
        label = sample.get("label", sample.get("labels", "unknown"))
    elif isinstance(sample, (tuple, list)) and len(sample) >= 2:
        raw_img, label = sample[0], sample[1]
    else:
        raise TypeError(f"Unsupported dataset sample format: {type(sample).__name__}")

    if hasattr(label, "item"):
        label = label.item()
    return raw_img, str(label)


def _iter_dataset(ds: Any) -> Iterable[Tuple[int, Any]]:
    """Iterate index and item over indexable or iterable datasets."""
    if hasattr(ds, "__len__") and hasattr(ds, "__getitem__"):
        for idx in range(len(ds)):
            yield idx, ds[idx]
    else:
        for idx, item in enumerate(ds):
            yield idx, item


def audit_datasets(
    train_ds: Any,
    val_ds: Any,
    hash_threshold: int = 4,
    border_pct: float = 0.05,
    report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Audit in-memory train/val datasets (PyTorch, ImageFolder, or Hugging Face) for leakage and shortcuts."""
    split_inputs = [(name, ds) for name, ds in (("train", train_ds), ("val", val_ds)) if ds is not None]
    split_counts: Dict[str, int] = {}
    classes = set()
    hash_entries: List[Tuple[str, str, np.ndarray]] = []
    X_border: List[List[float]] = []
    y_border: List[str] = []
    dim_by_class: Dict[str, set] = defaultdict(set)
    camera_by_class: Dict[str, set] = defaultdict(set)

    for split_name, ds in split_inputs:
        count = 0
        for idx, sample in _iter_dataset(ds):
            raw_img, label = _unpack_sample(sample)
            img_bgr, size, camera = _extract_image_and_meta(raw_img)
            img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

            hash_entries.append((f"{split_name}[{idx}]", split_name, img_gray))
            X_border.append(extract_border_features(img_bgr, border_pct=border_pct))
            y_border.append(label)
            dim_by_class[label].add(size)
            if camera:
                camera_by_class[label].add(camera)

            classes.add(label)
            count += 1
        split_counts[split_name] = count

    total_images = sum(split_counts.values())
    if total_images == 0:
        raise ValueError("No images found in the provided datasets.")

    console.print(Panel.fit("[bold cyan]cv-data-audit[/bold cyan] scanning [yellow]in-memory datasets[/yellow]"))
    console.print(
        f"Found [bold]{total_images}[/bold] images across splits [cyan]{set(split_counts.keys())}[/cyan] "
        f"and classes [green]{classes}[/green]\n"
    )

    with console.status("[bold green]Auditing dataset..."):
        dups = find_cross_split_duplicates(hash_entries, max_dist=hash_threshold)
        border_res = evaluate_border_shortcut(X_border, y_border)
        meta_warnings = evaluate_metadata_leaks(dim_by_class, camera_by_class)

    table = Table(title="Pre-Flight Audit Results", show_header=True, header_style="bold magenta")
    table.add_column("Check", style="bold")
    table.add_column("Finding")
    table.add_column("Risk Level")

    table.add_row(
        "Cross-Split Near-Duplicates",
        f"{len(dups)} leaked pairs found across splits",
        "[bold red]HIGH[/bold red]" if dups else "[bold green]PASS[/bold green]",
    )
    if border_res["status"] == "ok":
        b_risk = "[bold red]HIGH[/bold red]" if border_res["leak_severity"] == "HIGH" else "[bold green]PASS[/bold green]"
        b_msg = f"Border-only accuracy: {border_res['border_only_accuracy']}% (Baseline: {border_res['baseline_accuracy']}%)"
    else:
        b_risk, b_msg = "[yellow]SKIPPED[/yellow]", border_res["reason"]

    table.add_row(f"Outer {border_pct * 100:g}% Border Shortcut", b_msg, b_risk)
    table.add_row(
        "EXIF & Dimension Fingerprints",
        "; ".join(meta_warnings) if meta_warnings else "No resolution or EXIF camera leaks detected",
        "[bold red]HIGH[/bold red]" if meta_warnings else "[bold green]PASS[/bold green]",
    )
    console.print(table)

    if dups:
        console.print("\n[bold red]Top Cross-Split Leaks:[/bold red]")
        for item in dups[:5]:
            console.print(
                f"  - \\[{item['split_a']}] {item['file_a']} <--> \\[{item['split_b']}] {item['file_b']} (dist={item['distance']})"
            )

    report = {
        "total_images": total_images,
        "splits": split_counts,
        "classes": sorted(classes),
        "cross_split_duplicates": {
            "count": len(dups),
            "risk_level": "HIGH" if dups else "PASS",
            "pairs": dups,
        },
        "border_shortcut": border_res,
        "metadata_leaks": {
            "count": len(meta_warnings),
            "risk_level": "HIGH" if meta_warnings else "PASS",
            "warnings": meta_warnings,
        },
    }
    if report_path is not None:
        generate_html_report({**report, "border_pct": border_pct}, Path(report_path))
        console.print(f"\n[bold green]Visual HTML report saved to {report_path}[/bold green]")
    return report
