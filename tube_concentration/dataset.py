from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, List, Sequence, Union

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import LeaveOneOut

from .detector import TubeHeadDetector
from .regressor import ConcentrationRegressor


def generate_mock_tube_image(
    concentration: float,
    min_conc: float,
    max_conc: float,
    image_size: tuple[int, int] = (420, 320),
    seed: int = 0,
) -> Image.Image:
    height, width = image_size
    rng = np.random.default_rng(seed)

    conc_log = np.log10(concentration)
    min_log = np.log10(min_conc)
    max_log = np.log10(max_conc)
    ratio = (conc_log - min_log) / (max_log - min_log + 1e-8)
    ratio = float(np.clip(ratio, 0.0, 1.0))

    low_color = np.array([232, 205, 118], dtype=np.float32)
    high_color = np.array([60, 42, 20], dtype=np.float32)
    liquid_color = low_color * (1.0 - ratio) + high_color * ratio
    liquid_color = tuple(int(v) for v in liquid_color.clip(0, 255))

    image = np.full((height, width, 3), (245, 242, 235), dtype=np.uint8)

    cx = width // 2 + int(rng.integers(-8, 9))
    cy = int(height * 0.22) + int(rng.integers(-4, 5))
    outer_radius = 38 + int(rng.integers(-2, 3))
    body_half_width = int(round(outer_radius * 0.92))
    body_bottom = height - 32

    cv2.circle(image, (cx, cy), outer_radius, (252, 252, 252), thickness=-1, lineType=cv2.LINE_AA)
    cv2.rectangle(
        image,
        (cx - body_half_width, cy),
        (cx + body_half_width, body_bottom),
        (252, 252, 252),
        thickness=-1,
        lineType=cv2.LINE_AA,
    )
    cv2.circle(image, (cx, cy), outer_radius, (82, 82, 82), thickness=4, lineType=cv2.LINE_AA)
    cv2.rectangle(
        image,
        (cx - body_half_width, cy),
        (cx + body_half_width, body_bottom),
        (82, 82, 82),
        thickness=4,
        lineType=cv2.LINE_AA,
    )

    inner_half_width = body_half_width - 10
    liquid_top = cy + 10
    liquid_bottom = body_bottom - 18
    cv2.circle(
        image,
        (cx, cy + 4),
        outer_radius - 12,
        liquid_color,
        thickness=-1,
        lineType=cv2.LINE_AA,
    )
    cv2.rectangle(
        image,
        (cx - inner_half_width, liquid_top),
        (cx + inner_half_width, liquid_bottom),
        liquid_color,
        thickness=-1,
        lineType=cv2.LINE_AA,
    )

    stripe_boost = int(40 + 85 * ratio)
    stripe_color = tuple(min(255, channel + stripe_boost) for channel in liquid_color)
    for x in range(cx - inner_half_width + 6, cx + inner_half_width - 4, 22):
        cv2.rectangle(
            image,
            (x, liquid_top),
            (x + 4, liquid_bottom),
            stripe_color,
            thickness=-1,
        )

    cv2.ellipse(
        image,
        center=(cx - 10, cy - 6),
        axes=(12, 18),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=(255, 255, 255),
        thickness=-1,
    )
    cv2.rectangle(
        image,
        (cx + inner_half_width - 10, liquid_top + 6),
        (cx + inner_half_width - 5, liquid_bottom - 8),
        tuple(min(255, channel + 32) for channel in liquid_color),
        thickness=-1,
    )

    gradient = np.linspace(0.97, 1.02, width, dtype=np.float32)[None, :, None]
    image = np.clip(image.astype(np.float32) * gradient, 0, 255)
    noise = rng.normal(loc=0.0, scale=2.0, size=image.shape).astype(np.float32)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)

    return Image.fromarray(image, mode="RGB")


def build_mock_dataset(
    concentrations: Sequence[float],
    output_dir: Union[str, Path],
    prefix: str,
    generator_fn: Callable[..., Image.Image],
    image_size: tuple[int, int],
    reference_min_conc: float | None = None,
    reference_max_conc: float | None = None,
) -> List[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    min_conc = min(concentrations) if reference_min_conc is None else reference_min_conc
    max_conc = max(concentrations) if reference_max_conc is None else reference_max_conc

    image_paths: List[Path] = []
    for idx, concentration in enumerate(concentrations):
        image = generator_fn(
            concentration=concentration,
            min_conc=min_conc,
            max_conc=max_conc,
            image_size=image_size,
            seed=idx + 123,
        )
        image_path = output_dir / f"{prefix}_{idx:02d}_{concentration:.1f}ng.png"
        image.save(image_path)
        image_paths.append(image_path)

    return image_paths


def standardize_dataset_with_hough(
    image_paths: Sequence[Union[str, Path]],
    detector: TubeHeadDetector,
    output_dir: Union[str, Path],
) -> List[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    standardized_paths: List[Path] = []
    for image_path in image_paths:
        roi_image, _, _ = detector.standardize_roi(image_path)
        image_path = Path(image_path)
        roi_path = output_dir / f"{image_path.stem}_roi.png"
        roi_image.save(roi_path)
        standardized_paths.append(roi_path)

    return standardized_paths


def load_labeled_roi_dataset(
    labels_csv_path: Union[str, Path],
    dataset_root: Union[str, Path, None] = None,
) -> tuple[List[Path], np.ndarray]:
    labels_csv_path = Path(labels_csv_path)
    dataset_root = Path(dataset_root) if dataset_root is not None else labels_csv_path.parent

    if not labels_csv_path.exists():
        raise FileNotFoundError(f"Label file not found: {labels_csv_path}")

    image_paths: List[Path] = []
    labels: List[float] = []

    with labels_csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required_columns = {"image_path", "concentration_ng_ml"}
        if reader.fieldnames is None or not required_columns.issubset(set(reader.fieldnames)):
            raise ValueError("labels.csv must contain image_path and concentration_ng_ml columns.")

        for row_idx, row in enumerate(reader, start=2):
            image_path_text = (row.get("image_path") or "").strip()
            concentration_text = (row.get("concentration_ng_ml") or "").strip()

            if not image_path_text or not concentration_text:
                raise ValueError(f"labels.csv row {row_idx} has empty fields.")

            image_path = Path(image_path_text)
            if not image_path.is_absolute():
                image_path = dataset_root / image_path

            if not image_path.exists():
                raise FileNotFoundError(f"labels.csv row {row_idx} points to missing file: {image_path}")

            try:
                concentration = float(concentration_text)
            except ValueError as exc:
                raise ValueError(
                    f"labels.csv row {row_idx} has invalid concentration: {concentration_text}"
                ) from exc

            image_paths.append(image_path.resolve())
            labels.append(concentration)

    if not image_paths:
        raise ValueError("labels.csv does not contain any samples.")

    return image_paths, np.asarray(labels, dtype=np.float32)


def evaluate_with_leave_one_out(
    X: np.ndarray,
    y: np.ndarray,
    image_paths: Sequence[Union[str, Path]],
    regressor_type: str = "svr",
    regressor_kwargs: dict | None = None,
) -> tuple[float, List[dict[str, float | str]]]:
    loo = LeaveOneOut()
    rows: List[dict[str, float | str]] = []

    for train_idx, test_idx in loo.split(X):
        regressor = ConcentrationRegressor(
            regressor_type=regressor_type,
            **(regressor_kwargs or {}),
        )
        regressor.train(X[train_idx], y[train_idx])
        pred = float(regressor.predict(X[test_idx])[0])
        true_value = float(y[test_idx][0])
        image_path = Path(image_paths[test_idx[0]])
        rows.append(
            {
                "image_name": image_path.name,
                "true_concentration_ng_ml": true_value,
                "pred_concentration_ng_ml": pred,
                "abs_error_ng_ml": abs(pred - true_value),
            }
        )

    loo_mae = mean_absolute_error(
        [row["true_concentration_ng_ml"] for row in rows],
        [row["pred_concentration_ng_ml"] for row in rows],
    )
    return float(loo_mae), rows


def save_prediction_report(
    rows: Sequence[dict[str, float | str]],
    csv_path: Union[str, Path],
) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError("rows cannot be empty.")

    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
