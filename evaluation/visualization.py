"""Camera/BEV qualitative visualization for command-conditioned ego plans."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image


def _confidence_ellipse(ax, center: np.ndarray, std: np.ndarray, color: str, alpha: float) -> None:
    from matplotlib.patches import Ellipse

    ellipse = Ellipse(
        xy=(center[1], center[0]),
        width=max(2.0 * std[1], 0.05),
        height=max(2.0 * std[0], 0.05),
        angle=0.0,
        facecolor=color,
        edgecolor=color,
        alpha=alpha,
        linewidth=0.6,
    )
    ax.add_patch(ellipse)


def save_trajectory_visualization(
    image_path: str | Path,
    instruction: str,
    prediction_xy: np.ndarray,
    target_xy: np.ndarray | None,
    output_path: str | Path,
    valid_mask: np.ndarray | None = None,
    predicted_std: np.ndarray | None = None,
    title: str | None = None,
    right_positive: bool = False,
) -> Path:
    try:
        import matplotlib

        # Evaluation and CI render files only; an interactive Tk/Qt backend is unnecessary and
        # fails on many Windows and Linux compute nodes.
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("matplotlib is required for visualizations") from error
    prediction = np.asarray(prediction_xy, dtype=np.float64)
    target = None if target_xy is None else np.asarray(target_xy, dtype=np.float64)
    if right_positive:
        # Reflect the displayed lateral coordinate while preserving the source arrays.
        prediction = prediction * [1.0, -1.0]
        if target is not None:
            target = target * [1.0, -1.0]
    mask = np.ones(len(prediction), dtype=bool) if valid_mask is None else np.asarray(valid_mask, bool)
    if prediction.shape != (len(mask), 2):
        raise ValueError("prediction_xy must have shape [T, 2]")

    with Image.open(image_path) as raw:
        camera = raw.convert("RGB")
    fig, (image_axis, bev_axis) = plt.subplots(1, 2, figsize=(13.5, 5.5), constrained_layout=True)
    image_axis.imshow(camera)
    image_axis.axis("off")
    image_axis.set_title(title or Path(image_path).name)

    visible_prediction = prediction[mask]
    bev_axis.plot(
        visible_prediction[:, 1],
        visible_prediction[:, 0],
        "o-",
        color="#1f77b4",
        linewidth=2.2,
        markersize=4,
        label="Prediction",
    )
    if target is not None:
        visible_target = target[mask]
        bev_axis.plot(
            visible_target[:, 1],
            visible_target[:, 0],
            "o-",
            color="#2ca02c",
            linewidth=2.2,
            markersize=4,
            label="Ground truth",
        )
    if predicted_std is not None:
        std = np.asarray(predicted_std, dtype=np.float64)
        for point, uncertainty, is_valid in zip(prediction, std, mask, strict=True):
            if is_valid:
                _confidence_ellipse(bev_axis, point, uncertainty, "#1f77b4", alpha=0.10)

    bev_axis.scatter([0], [0], marker="^", s=120, c="#d62728", label="Ego")
    bev_axis.axvline(0, color="#aaaaaa", linewidth=0.8, linestyle="--")
    bev_axis.set_xlabel("Lateral position (m), right positive" if right_positive else "Lateral y (m), left positive")
    bev_axis.set_ylabel("Longitudinal x (m), forward positive")
    bev_axis.set_aspect("equal", adjustable="datalim")
    bev_axis.grid(True, alpha=0.25)
    bev_axis.legend(loc="best")
    bev_axis.set_title("Command-conditioned ego plan")
    fig.suptitle(instruction, fontsize=11, wrap=True)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destination


def create_trajectory_grid(
    visualization_paths: Sequence[str | Path],
    output_path: str | Path,
    columns: int = 3,
) -> Path:
    if not visualization_paths:
        raise ValueError("At least one visualization is required")
    from PIL import ImageOps

    opened = [Image.open(path).convert("RGB") for path in visualization_paths]
    try:
        thumbnail_width = 500
        thumbnails = []
        for image in opened:
            ratio = thumbnail_width / image.width
            resized = image.resize((thumbnail_width, int(image.height * ratio)), Image.Resampling.LANCZOS)
            thumbnails.append(resized)
        cell_height = max(image.height for image in thumbnails)
        rows = (len(thumbnails) + columns - 1) // columns
        canvas = Image.new("RGB", (columns * thumbnail_width, rows * cell_height), "white")
        for index, image in enumerate(thumbnails):
            padded = ImageOps.pad(image, (thumbnail_width, cell_height), color="white")
            canvas.paste(padded, ((index % columns) * thumbnail_width, (index // columns) * cell_height))
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(destination, quality=90)
        return destination
    finally:
        for image in opened:
            image.close()
