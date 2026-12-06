from pathlib import Path
from dataclasses import dataclass
from typing import List
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
@dataclass
class ImageRecord:
    path: Path
    split: str
    label: str
def crawl_dataset(root_dir: Path) -> List[ImageRecord]:
    records = []
    for path in root_dir.rglob("*"):
        if path.suffix.lower() in IMAGE_EXTS and path.is_file():
            rel_parts = path.relative_to(root_dir).parts
            if len(rel_parts) >= 3:
                records.append(ImageRecord(path=path, split=rel_parts[0], label=rel_parts[1]))
    return records
