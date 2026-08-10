"""Machine-readable JSON and standalone HTML evaluation reports."""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils.serialization import atomic_write_json


def write_metrics_json(
    path: str | Path,
    metrics: dict[str, float],
    metadata: dict[str, Any] | None = None,
) -> Path:
    destination = Path(path)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "metadata": metadata or {},
    }
    atomic_write_json(destination, payload)
    return destination


def _metric_table(metrics: dict[str, float]) -> str:
    rows = []
    for name, value in sorted(metrics.items()):
        display_name = name.replace("_", " ").title()
        formatted = f"{value:.6f}" if abs(value) < 1000 else f"{value:,.2f}"
        rows.append(
            f"<tr><td>{html.escape(display_name)}</td><td class='number'>{formatted}</td></tr>"
        )
    return "\n".join(rows)


def write_html_report(
    path: str | Path,
    metrics: dict[str, float],
    metadata: dict[str, Any],
    visualizations: Sequence[str | Path] = (),
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image_cards = []
    for image_path in visualizations:
        image = Path(image_path)
        try:
            source = image.resolve().relative_to(destination.parent.resolve()).as_posix()
        except ValueError:
            source = image.resolve().as_uri()
        image_cards.append(
            f"<figure><img src='{html.escape(source)}' loading='lazy'><figcaption>"
            f"{html.escape(image.stem)}</figcaption></figure>"
        )
    metadata_pre = html.escape(json.dumps(metadata, indent=2, ensure_ascii=False))
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RoadVLA evaluation report</title>
  <style>
    body {{ font-family: Inter, system-ui, sans-serif; max-width: 1200px; margin: 2rem auto;
            padding: 0 1.5rem; color: #20242a; background: #f7f8fa; }}
    h1, h2 {{ color: #152238; }}
    .panel {{ background: white; border: 1px solid #dfe3e8; border-radius: 10px;
              padding: 1.25rem; margin: 1rem 0; box-shadow: 0 2px 5px #0000000c; }}
    table {{ border-collapse: collapse; width: 100%; }}
    td {{ padding: .55rem .7rem; border-bottom: 1px solid #eceff2; }}
    td.number {{ text-align: right; font-variant-numeric: tabular-nums; font-family: monospace; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 1rem; }}
    figure {{ margin: 0; background: white; border: 1px solid #dfe3e8; padding: .5rem; }}
    img {{ width: 100%; height: auto; display: block; }}
    figcaption {{ margin-top: .4rem; color: #59636e; font-size: .85rem; }}
    pre {{ overflow: auto; background: #111827; color: #e5e7eb; padding: 1rem; border-radius: 6px; }}
  </style>
</head>
<body>
  <h1>RoadVLA evaluation report</h1>
  <p>Generated {datetime.now(timezone.utc).isoformat()}</p>
  <section class="panel"><h2>Metrics</h2><table>{_metric_table(metrics)}</table></section>
  <section class="panel"><h2>Run metadata</h2><pre>{metadata_pre}</pre></section>
  <h2>Qualitative samples</h2>
  <section class="grid">{''.join(image_cards) or '<p>No visualizations requested.</p>'}</section>
</body>
</html>
"""
    destination.write_text(document, encoding="utf-8")
    return destination

