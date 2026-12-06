import numpy as np
from PIL import Image
from typer.testing import CliRunner

from cv_data_audit import audit_datasets
from cv_data_audit.cli import app
from cv_data_audit.scanner import crawl_dataset


def _make_textured_image(rng: np.random.Generator, size=(64, 64), border_rgb=None) -> np.ndarray:
    """Create a deterministic RGB uint8 image with an optional solid outer border."""
    h, w = size
    img = rng.integers(40, 200, size=(h, w, 3), dtype=np.uint8)
    if border_rgb is not None:
        bh = max(2, int(h * 0.08))
        bw = max(2, int(w * 0.08))
        img[:bh, :] = border_rgb
        img[-bh:, :] = border_rgb
        img[:, :bw] = border_rgb
        img[:, -bw:] = border_rgb
    return img


def test_crawl_dataset_and_cli_dedupe(tmp_path):
    rng = np.random.default_rng(123)
    shared = _make_textured_image(rng, size=(64, 64))

    for split in ("train", "val"):
        for cls in ("cat", "dog"):
            (tmp_path / split / cls).mkdir(parents=True)

    # Save identical image across train and val to trigger cross-split duplicate detection
    Image.fromarray(shared).save(tmp_path / "train" / "cat" / "dup_train.png")
    Image.fromarray(shared).save(tmp_path / "val" / "cat" / "dup_val.png")

    # Add distinct images so both classes have enough samples
    for i in range(5):
        Image.fromarray(_make_textured_image(rng, size=(64, 64))).save(
            tmp_path / "train" / "cat" / f"cat_{i}.png"
        )
        Image.fromarray(_make_textured_image(rng, size=(64, 64))).save(
            tmp_path / "train" / "dog" / f"dog_{i}.png"
        )
    Image.fromarray(_make_textured_image(rng, size=(64, 64))).save(
        tmp_path / "val" / "dog" / "val_dog_0.png"
    )

    # Non-image file should be ignored by crawl_dataset
    (tmp_path / "train" / "cat" / "notes.txt").write_text("ignore me", encoding="utf-8")

    records = crawl_dataset(tmp_path)
    assert len(records) == 13
    assert {r.split for r in records} == {"train", "val"}
    assert {r.label for r in records} == {"cat", "dog"}

    runner = CliRunner()
    result = runner.invoke(app, [str(tmp_path), "--dedupe"])
    assert result.exit_code == 0, result.output
    assert "Pre-Flight Audit Results" in result.output

    quarantined = tmp_path / "_quarantine" / "dup_val.png"
    assert quarantined.exists()
    assert not (tmp_path / "val" / "cat" / "dup_val.png").exists()


def test_audit_datasets_numpy_tuple_leaks():
    rng = np.random.default_rng(7)
    shared = _make_textured_image(rng, size=(64, 64), border_rgb=(255, 255, 255))

    train_ds = []
    val_ds = []

    # Class 0 has bright white border; Class 1 has black border -> strong border shortcut
    for i in range(8):
        img_0 = shared if i == 0 else _make_textured_image(rng, size=(64, 64), border_rgb=(255, 255, 255))
        img_1 = _make_textured_image(rng, size=(64, 64), border_rgb=(0, 0, 0))
        train_ds.append((img_0, 0))
        train_ds.append((img_1, 1))

    val_ds.append((shared, 0))
    val_ds.append((_make_textured_image(rng, size=(64, 64), border_rgb=(255, 255, 255)), 0))
    val_ds.append((_make_textured_image(rng, size=(64, 64), border_rgb=(0, 0, 0)), 1))
    val_ds.append((_make_textured_image(rng, size=(64, 64), border_rgb=(0, 0, 0)), 1))

    report = audit_datasets(train_ds, val_ds)

    assert report["total_images"] == 20
    assert report["splits"] == {"train": 16, "val": 4}
    assert report["cross_split_duplicates"]["count"] >= 1
    assert report["cross_split_duplicates"]["risk_level"] == "HIGH"
    assert report["border_shortcut"]["status"] == "ok"
    assert report["border_shortcut"]["leak_severity"] == "HIGH"
    assert report["metadata_leaks"]["risk_level"] == "PASS"


def test_audit_datasets_hf_dict_pil_resolution_leak():
    rng = np.random.default_rng(99)

    # Class "benign" at 32x32, class "malignant" at 48x48 -> disjoint resolution leak
    train_ds = []
    val_ds = []
    for _ in range(5):
        train_ds.append(
            {"image": Image.fromarray(_make_textured_image(rng, size=(32, 32))), "label": "benign"}
        )
        train_ds.append(
            {"image": Image.fromarray(_make_textured_image(rng, size=(48, 48))), "label": "malignant"}
        )

    val_ds.append(
        {"image": Image.fromarray(_make_textured_image(rng, size=(32, 32))), "label": "benign"}
    )
    val_ds.append(
        {"image": Image.fromarray(_make_textured_image(rng, size=(48, 48))), "label": "malignant"}
    )

    report = audit_datasets(train_ds, val_ds)

    assert report["total_images"] == 12
    assert report["classes"] == ["benign", "malignant"]
    assert report["cross_split_duplicates"]["count"] == 0
    assert report["metadata_leaks"]["risk_level"] == "HIGH"
    assert any("Disjoint image resolutions detected" in w for w in report["metadata_leaks"]["warnings"])
