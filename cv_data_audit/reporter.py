import base64
import html
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image, ImageDraw


def _pil_to_base64_png(im: Image.Image) -> str:
    buf = BytesIO()
    im.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _encode_file_thumbnail(path_str: str, max_size: int = 240) -> Optional[str]:
    """Load an image file if it exists on disk and return a base64 PNG data URI."""
    try:
        path = Path(path_str)
        if not path.is_file():
            return None
        with Image.open(path) as im:
            thumb = im.convert("RGB")
            thumb.thumbnail((max_size, max_size))
            return _pil_to_base64_png(thumb)
    except Exception:
        return None


def _generate_border_mask_preview(
    sample_path: Optional[str] = None,
    border_pct: float = 0.05,
) -> str:
    """Create a base64 PNG showing the outer border strip vs masked center 90%."""
    size = 240
    base_arr: Optional[np.ndarray] = None
    if sample_path:
        try:
            p = Path(sample_path)
            if p.is_file():
                with Image.open(p) as im:
                    base_arr = np.asarray(im.convert("RGB").resize((size, size)), dtype=np.uint8)
        except Exception:
            base_arr = None

    if base_arr is None:
        # Synthetic textured canvas when no disk file path is provided
        yy, xx = np.mgrid[0:size, 0:size]
        checker = ((xx // 16 + yy // 16) % 2) * 24 + 42
        base_arr = np.stack([checker, checker + 10, checker + 24], axis=-1).astype(np.uint8)

    bh = max(2, int(size * border_pct))
    bw = max(2, int(size * border_pct))

    masked = base_arr.copy()
    # Dim the ignored interior region so the active outer border stands out clearly
    center = masked[bh:-bh, bw:-bw].astype(np.float32) * 0.22
    masked[bh:-bh, bw:-bw] = np.clip(center, 0, 255).astype(np.uint8)

    preview = Image.fromarray(masked)
    draw = ImageDraw.Draw(preview)
    # Highlight outer edge and inner mask boundary in bright cyan
    draw.rectangle([0, 0, size - 1, size - 1], outline=(34, 211, 238), width=2)
    draw.rectangle([bw, bh, size - 1 - bw, size - 1 - bh], outline=(34, 211, 238), width=2)
    return _pil_to_base64_png(preview)


def _badge_class(level: str) -> str:
    upper = level.upper()
    if upper == "HIGH":
        return "badge-high"
    if upper in ("PASS", "LOW"):
        return "badge-pass"
    return "badge-skip"


def generate_html_report(report: Dict[str, Any], output_path: Path) -> Path:
    """Render a self-contained dark-mode HTML visual audit report."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    total_images = int(report.get("total_images", 0))
    splits = report.get("splits", {})
    classes = report.get("classes", [])
    dups = report.get("cross_split_duplicates", {})
    dup_count = int(dups.get("count", 0))
    dup_risk = str(dups.get("risk_level", "HIGH" if dup_count else "PASS"))
    pairs = dups.get("pairs", [])

    border = report.get("border_shortcut", {})
    border_status = border.get("status", "skipped")
    if border_status == "ok":
        border_val = f"{border.get('border_only_accuracy', 0)}% vs {border.get('baseline_accuracy', 0)}%"
        border_sub = f"Border-only LogisticRegression vs majority baseline"
        border_risk = "HIGH" if border.get("leak_severity") == "HIGH" else "PASS"
    else:
        border_val = "SKIPPED"
        border_sub = str(border.get("reason", "Insufficient samples per class"))
        border_risk = "SKIPPED"

    meta = report.get("metadata_leaks", {})
    meta_warnings = meta.get("warnings", [])
    meta_count = int(meta.get("count", len(meta_warnings)))
    meta_risk = str(meta.get("risk_level", "HIGH" if meta_warnings else "PASS"))

    border_pct = float(report.get("border_pct", 0.05))
    sample_path = report.get("sample_image_path")
    if not sample_path and pairs:
        sample_path = pairs[0].get("file_a")
    border_preview_uri = _generate_border_mask_preview(sample_path=sample_path, border_pct=border_pct)

    split_summary = ", ".join(f"{html.escape(str(k))}: {v}" for k, v in splits.items()) or "N/A"
    class_summary = ", ".join(html.escape(str(c)) for c in classes) or "N/A"

    pair_cards = []
    for idx, pair in enumerate(pairs[:10], start=1):
        fa = str(pair.get("file_a", ""))
        fb = str(pair.get("file_b", ""))
        sa = html.escape(str(pair.get("split_a", "")))
        sb = html.escape(str(pair.get("split_b", "")))
        dist = pair.get("distance", 0)

        thumb_a = _encode_file_thumbnail(fa)
        thumb_b = _encode_file_thumbnail(fb)

        img_a_html = (
            f'<img src="{thumb_a}" alt="Split A image" />'
            if thumb_a
            else '<div class="no-preview">In-memory sample (no disk path)</div>'
        )
        img_b_html = (
            f'<img src="{thumb_b}" alt="Split B image" />'
            if thumb_b
            else '<div class="no-preview">In-memory sample (no disk path)</div>'
        )

        pair_cards.append(
            f"""
            <div class="pair-card">
              <div class="pair-header">
                <span>Pair #{idx}</span>
                <span class="badge badge-high">Hamming Distance: {dist}</span>
              </div>
              <div class="pair-grid">
                <div class="thumb-box">
                  <div class="split-tag">[{sa}]</div>
                  {img_a_html}
                  <div class="path-label">{html.escape(fa)}</div>
                </div>
                <div class="thumb-box">
                  <div class="split-tag">[{sb}]</div>
                  {img_b_html}
                  <div class="path-label">{html.escape(fb)}</div>
                </div>
              </div>
            </div>
            """
        )

    pairs_html = (
        "\n".join(pair_cards)
        if pair_cards
        else '<div class="empty-state">No cross-split near-duplicates detected.</div>'
    )

    warnings_html = (
        "<ul>" + "".join(f"<li>{html.escape(str(w))}</li>" for w in meta_warnings) + "</ul>"
        if meta_warnings
        else '<div class="empty-state">No disjoint resolution or EXIF camera model leaks detected.</div>'
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>cv-data-audit Visual Report</title>
  <style>
    :root {{
      --bg: #0b1120;
      --panel: #111827;
      --panel-2: #1e293b;
      --border: #273549;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #22d3ee;
      --high-bg: rgba(239, 68, 68, 0.16);
      --high-fg: #f87171;
      --pass-bg: rgba(34, 197, 94, 0.16);
      --pass-fg: #4ade80;
      --skip-bg: rgba(234, 179, 8, 0.16);
      --skip-fg: #facc15;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 32px 24px 64px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top right, #16223b 0%, var(--bg) 55%);
      color: var(--text);
      line-height: 1.5;
    }}
    .container {{ max-width: 1120px; margin: 0 auto; }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      flex-wrap: wrap;
      gap: 12px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 18px;
      margin-bottom: 28px;
    }}
    h1 {{ margin: 0; font-size: 1.75rem; color: #f8fafc; letter-spacing: -0.02em; }}
    h1 span {{ color: var(--accent); }}
    .subtitle {{ color: var(--muted); font-size: 0.92rem; margin-top: 4px; }}
    .meta-pills {{ color: var(--muted); font-size: 0.85rem; }}
    .summary-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 16px;
      margin-bottom: 32px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
    }}
    .card-label {{
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin-bottom: 8px;
    }}
    .card-value {{
      font-size: 1.55rem;
      font-weight: 700;
      color: #f8fafc;
      margin-bottom: 8px;
    }}
    .card-foot {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .badge {{
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 700;
      letter-spacing: 0.04em;
    }}
    .badge-high {{ background: var(--high-bg); color: var(--high-fg); border: 1px solid rgba(248, 113, 113, 0.35); }}
    .badge-pass {{ background: var(--pass-bg); color: var(--pass-fg); border: 1px solid rgba(74, 222, 128, 0.35); }}
    .badge-skip {{ background: var(--skip-bg); color: var(--skip-fg); border: 1px solid rgba(250, 204, 21, 0.35); }}
    section {{ margin-bottom: 32px; }}
    h2 {{
      font-size: 1.15rem;
      margin: 0 0 14px;
      color: #f1f5f9;
      border-left: 3px solid var(--accent);
      padding-left: 10px;
    }}
    .border-panel {{
      display: flex;
      flex-wrap: wrap;
      gap: 24px;
      align-items: center;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
    }}
    .border-panel img {{
      width: 240px;
      height: 240px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #020617;
    }}
    .border-desc {{ flex: 1; min-width: 240px; color: var(--muted); font-size: 0.94rem; }}
    .border-desc strong {{ color: var(--text); }}
    .pair-card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      margin-bottom: 16px;
    }}
    .pair-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 12px;
      font-weight: 600;
    }}
    .pair-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 16px;
    }}
    .thumb-box {{
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      text-align: center;
    }}
    .thumb-box img {{
      max-width: 100%;
      max-height: 220px;
      border-radius: 6px;
      display: block;
      margin: 8px auto;
    }}
    .split-tag {{
      font-size: 0.78rem;
      font-weight: 700;
      color: var(--accent);
    }}
    .path-label {{
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.76rem;
      color: var(--muted);
      word-break: break-all;
      margin-top: 6px;
    }}
    .no-preview {{
      padding: 36px 12px;
      color: var(--muted);
      font-size: 0.85rem;
      border: 1px dashed var(--border);
      border-radius: 6px;
      margin: 8px 0;
    }}
    .empty-state {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      color: var(--muted);
    }}
    ul {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 24px 18px 38px;
      margin: 0;
      color: var(--high-fg);
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1><span>cv-data-audit</span> Pre-Flight Report</h1>
        <div class="subtitle">Dataset leakage, border shortcut, and metadata fingerprint analysis</div>
      </div>
      <div class="meta-pills">
        <div><strong>Splits:</strong> {split_summary}</div>
        <div><strong>Classes:</strong> {class_summary}</div>
      </div>
    </header>

    <div class="summary-grid">
      <div class="card">
        <div class="card-label">Total Images</div>
        <div class="card-value">{total_images}</div>
        <div class="card-foot"><span>{split_summary}</span></div>
      </div>
      <div class="card">
        <div class="card-label">Cross-Split Leaks</div>
        <div class="card-value">{dup_count}</div>
        <div class="card-foot">
          <span>64-bit dHash pairs</span>
          <span class="badge {_badge_class(dup_risk)}">{html.escape(dup_risk)}</span>
        </div>
      </div>
      <div class="card">
        <div class="card-label">Border Shortcut vs Baseline</div>
        <div class="card-value">{html.escape(border_val)}</div>
        <div class="card-foot">
          <span>{html.escape(border_sub)}</span>
          <span class="badge {_badge_class(border_risk)}">{html.escape(border_risk)}</span>
        </div>
      </div>
      <div class="card">
        <div class="card-label">Metadata Fingerprints</div>
        <div class="card-value">{meta_count} warning(s)</div>
        <div class="card-foot">
          <span>Resolution &amp; EXIF</span>
          <span class="badge {_badge_class(meta_risk)}">{html.escape(meta_risk)}</span>
        </div>
      </div>
    </div>

    <section>
      <h2>Outer {border_pct * 100:g}% Border Shortcut Probe Mask</h2>
      <div class="border-panel">
        <img src="{border_preview_uri}" alt="Outer border mask preview" />
        <div class="border-desc">
          <p><strong>Clever Hans Masking Region:</strong> The cyan frame marks the outer <strong>{border_pct * 100:g}%</strong> border pixels retained for 16-bin RGB histogram extraction on 128&times;128 resized images.</p>
          <p>The darkened interior (center {100 - border_pct * 200:g}% area) is masked out before training cross-validated Logistic Regression—so high accuracy indicates background frames, watermarks, or scanner edges are leaking class labels.</p>
        </div>
      </div>
    </section>

    <section>
      <h2>Cross-Split Near-Duplicate Pairs (Top {min(len(pairs), 10)} of {dup_count})</h2>
      {pairs_html}
    </section>

    <section>
      <h2>Metadata &amp; Resolution Fingerprints</h2>
      {warnings_html}
    </section>
  </div>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
