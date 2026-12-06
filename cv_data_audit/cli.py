from collections import Counter
import shutil
import typer
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from .scanner import crawl_dataset
from .detectors import detect_cross_split_duplicates, detect_border_shortcut, detect_metadata_leaks
from .reporter import generate_html_report

app = typer.Typer(help="Pre-flight dataset leakage & shortcut hunter for Computer Vision.")
console = Console()

@app.command()
def scan(
    dataset_dir: Path = typer.Argument(..., exists=True),
    hash_threshold: int = typer.Option(4, help="Max Hamming distance for near-duplicates"),
    dedupe: bool = typer.Option(False, "--dedupe", help="Move leaked val/test duplicates to _quarantine/"),
    report: Optional[Path] = typer.Option(None, "--report", help="Export visual HTML audit report"),
):
    console.print(Panel.fit(f"[bold cyan]cv-data-audit[/bold cyan] scanning [yellow]{dataset_dir}[/yellow]"))
    records = crawl_dataset(dataset_dir)
    if not records:
        console.print("[bold red]No images found![/bold red] Expected structure: dataset/split/class/img.jpg")
        raise typer.Exit(code=1)
    splits, classes = set(r.split for r in records), set(r.label for r in records)
    console.print(f"Found [bold]{len(records)}[/bold] images across splits [cyan]{splits}[/cyan] and classes [green]{classes}[/green]\n")
    with console.status("[bold green]Auditing dataset..."):
        dups = detect_cross_split_duplicates(records, max_dist=hash_threshold)
        border_res = detect_border_shortcut(records)
        meta_warnings = detect_metadata_leaks(records)
    table = Table(title="Pre-Flight Audit Results", show_header=True, header_style="bold magenta")
    table.add_column("Check", style="bold")
    table.add_column("Finding")
    table.add_column("Risk Level")
    table.add_row("Cross-Split Near-Duplicates", f"{len(dups)} leaked pairs found across splits", "[bold red]HIGH[/bold red]" if dups else "[bold green]PASS[/bold green]")
    if border_res["status"] == "ok":
        b_risk = "[bold red]HIGH[/bold red]" if border_res["leak_severity"] == "HIGH" else "[bold green]PASS[/bold green]"
        b_acc, base_acc = border_res["border_only_accuracy"], border_res["baseline_accuracy"]
        b_msg = f"Border-only accuracy: {b_acc}% (Baseline: {base_acc}%)"
    else:
        b_risk, b_msg = "[yellow]SKIPPED[/yellow]", border_res["reason"]
    table.add_row("Outer 5% Border Shortcut", b_msg, b_risk)
    table.add_row("EXIF & Dimension Fingerprints", "; ".join(meta_warnings) if meta_warnings else "No resolution or EXIF camera leaks detected", "[bold red]HIGH[/bold red]" if meta_warnings else "[bold green]PASS[/bold green]")
    console.print(table)
    if dups:
        console.print("\n[bold red]Top Cross-Split Leaks:[/bold red]")
        for item in dups[:5]:
            sa, fa, sb, fb, dist = item["split_a"], item["file_a"], item["split_b"], item["file_b"], item["distance"]
            console.print(f"  - \\[{sa}] {fa} <--> \\[{sb}] {fb} (dist={dist})")
        if dedupe:
            q_dir = dataset_dir / "_quarantine"
            q_dir.mkdir(exist_ok=True)
            moved = 0
            for item in dups:
                target = Path(item["file_a"]) if item["split_b"] == "train" else Path(item["file_b"])
                if target.exists():
                    shutil.move(str(target), str(q_dir / target.name))
                    moved += 1
            console.print(f"\n[bold yellow]Quarantined {moved} leaked duplicate(s) to {q_dir}[/bold yellow]")
    if report is not None:
        report_data = {
            "total_images": len(records),
            "splits": dict(Counter(r.split for r in records)),
            "classes": sorted(classes),
            "border_pct": 0.05,
            "sample_image_path": str(records[0].path),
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
        generate_html_report(report_data, report)
        console.print(f"\n[bold green]Visual HTML report saved to {report}[/bold green]")

if __name__ == "__main__":
    app()
