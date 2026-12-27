"""Render the camera grid and the measured prediction used in the README."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ORDER = ["FRONT_LEFT", "FRONT", "FRONT_RIGHT", "BACK_LEFT", "BACK", "BACK_RIGHT"]


def render(views_file: Path, prediction_file: Path, output: Path) -> None:
    sample = json.loads(views_file.read_text(encoding="utf-8"))
    prediction = json.loads(prediction_file.read_text(encoding="utf-8"))
    points = prediction["trajectory"]
    x = np.array([0.0] + [-p["y"] for p in points])
    y = np.array([0.0] + [p["x"] for p in points])
    ink, accent, muted = "#10283d", "#006b73", "#45627c"
    fig = plt.figure(figsize=(16, 6.3), facecolor="#f5f8fa")
    fig.text(0.022, 0.921, "CARLA   /   Town01", fontsize=19, weight="bold", color=ink)
    command = prediction["navigation_command"]["command_type"].replace("_", " ").capitalize()
    fig.text(0.702, 0.924, command, fontsize=18, weight="bold", ha="right", color=accent)
    for i, label in enumerate(ORDER):
        left = 0.022 + (i % 3) * 0.23
        bottom = 0.56 - (i // 3) * 0.39
        ax = fig.add_axes((left, bottom, 0.222, 0.318))
        with Image.open(views_file.parent / sample["views"]["CAM_" + label]["image_path"]) as im:
            ax.imshow(im)
        ax.set_axis_off()
        fig.text(
            left,
            bottom - 0.034,
            label.replace("_", " ").title(),
            color=ink,
            fontsize=12,
            weight="bold",
        )
    ax = fig.add_axes((0.764, 0.17, 0.21, 0.698), facecolor="white")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(min(-4, x.min() - 4), max(23, x.max() + 4))
    ax.set_ylim(min(-2, y.min() - 2), max(37, y.max() + 4))
    ax.set_axisbelow(True)
    ax.grid(color="#dfebee")
    ax.axvline(0, ls="--", lw=1, color="#8faab9")
    for edge in ax.spines.values():
        edge.set_color("#d3e2eb")
    ax.plot(x, y, color=accent, lw=3, zorder=2)
    ax.scatter(x[1:], y[1:], color=accent, edgecolor="white", s=70, zorder=3)
    ax.scatter([0], [0], s=150, marker="^", color=ink, zorder=4)
    for k in (4, 8, 12):
        ax.annotate(
            f"{points[k - 1]['time']:g} s",
            (x[k], y[k]),
            xytext=(-8, 8) if k != 4 else (8, -3),
            ha="right" if k != 4 else "left",
            textcoords="offset points",
            weight="bold",
            color=ink,
            fontsize=11,
        )
    ax.tick_params(labelsize=10, colors=muted, length=0, pad=5)
    ax.set_xlabel("Right (m)", fontsize=12, color=muted)
    ax.set_ylabel("Forward (m)", fontsize=12, color=muted)
    fig.text(0.762, 0.924, "Predicted path", fontsize=18, weight="bold", color=ink)
    speed = sample["ego_state"]["speed_mps"]
    fig.text(
        0.022,
        0.047,
        f"Initial speed   {speed:.2f} m/s      •      {len(points)} waypoints      •      {prediction['waypoint_interval_seconds']:g} s intervals",
        fontsize=12,
        color=muted,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, default=Path("examples/carla/views.json"))
    parser.add_argument("--prediction", type=Path, default=Path("examples/carla/prediction.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/example.png"))
    args = parser.parse_args()
    render(args.views, args.prediction, args.output)
