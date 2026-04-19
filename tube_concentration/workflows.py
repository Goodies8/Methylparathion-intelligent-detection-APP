from __future__ import annotations

from pathlib import Path
from typing import List, Union

import cv2
from sklearn.metrics import mean_absolute_error

from .common import bgr_to_pil, load_bgr_image
from .dataset import evaluate_with_leave_one_out, load_labeled_roi_dataset, save_prediction_report
from .detector import crop_inner_patch_from_circle, detect_multiple_tubes_with_hough
from .features import FeatureExtractor
from .regressor import ConcentrationRegressor


def train_real_roi_dataset(
    labels_csv_path: Union[str, Path] = "data/labels.csv",
    dataset_root: Union[str, Path] = "data",
    artifact_dir: Union[str, Path] = "artifacts/real_roi",
) -> None:
    labels_csv_path = Path(labels_csv_path)
    dataset_root = Path(dataset_root)
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    image_paths, labels = load_labeled_roi_dataset(labels_csv_path, dataset_root=dataset_root)
    if len(image_paths) < 4:
        raise ValueError("At least 4 labeled ROI images are required for training.")

    extractor = FeatureExtractor(backbone="resnet18")
    print(f"[Info] device: {extractor.device}")
    print(f"[Info] backbone: {extractor.backbone}")
    print(f"[Info] feature dim: {extractor.feature_dim}")
    print(f"[Info] ROI samples: {len(image_paths)}")
    print(f"[Info] label range: {labels.min():.4f} ~ {labels.max():.4f} ng/mL")

    features = extractor.extract_features(image_paths, batch_size=4)
    print(f"[Info] feature matrix shape: {features.shape}")

    loo_mae, loo_rows = evaluate_with_leave_one_out(
        X=features,
        y=labels,
        image_paths=image_paths,
        regressor_type="svr",
    )
    loo_report_path = artifact_dir / "loo_predictions.csv"
    save_prediction_report(loo_rows, loo_report_path)
    print(f"[Info] leave-one-out MAE: {loo_mae:.4f} ng/mL")
    print(f"[Info] leave-one-out report: {loo_report_path.resolve()}")

    final_regressor = ConcentrationRegressor(regressor_type="svr")
    final_regressor.train(features, labels)
    model_path = artifact_dir / "concentration_regressor.pkl"
    final_regressor.save(model_path)

    train_predictions = final_regressor.predict(features)
    train_rows: List[dict[str, float | str]] = []
    for image_path, true_value, pred_value in zip(image_paths, labels, train_predictions):
        train_rows.append(
            {
                "image_name": Path(image_path).name,
                "true_concentration_ng_ml": float(true_value),
                "pred_concentration_ng_ml": float(pred_value),
                "abs_error_ng_ml": abs(float(pred_value) - float(true_value)),
            }
        )

    train_report_path = artifact_dir / "train_fit_predictions.csv"
    save_prediction_report(train_rows, train_report_path)
    train_mae = mean_absolute_error(labels, train_predictions)
    print(f"[Info] train-fit MAE: {train_mae:.4f} ng/mL")
    print(f"[Info] train-fit report: {train_report_path.resolve()}")
    print(f"[Info] saved model: {model_path.resolve()}")

    if len(image_paths) <= 8:
        print("[Warn] Sample count is still very small. Generalization is likely limited by data volume.")


def predict_multi_tube_image(
    image_path: Union[str, Path],
    model_path: Union[str, Path] = "artifacts/real_roi/concentration_regressor.pkl",
    artifact_dir: Union[str, Path] = "artifacts/multi_tube_predict",
    patch_size: int = 36,
    expected_count: int = 4,
) -> List[dict[str, float | int | str]]:
    image_path = Path(image_path)
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    detections = detect_multiple_tubes_with_hough(
        image_path=image_path,
        expected_count=expected_count,
    )
    extractor = FeatureExtractor(backbone="resnet18")
    regressor = ConcentrationRegressor.load(model_path)

    bgr = load_bgr_image(image_path)
    debug_image = bgr.copy()
    results: List[dict[str, float | int | str]] = []

    for idx, detection in enumerate(detections, start=1):
        roi_image = crop_inner_patch_from_circle(
            image=bgr,
            detection=detection,
            patch_size=patch_size,
        )
        roi_path = artifact_dir / f"{image_path.stem}_tube_{idx:02d}_roi.png"
        roi_image.save(roi_path)

        feature = extractor.extract_feature(roi_image).reshape(1, -1)
        pred = float(regressor.predict(feature)[0])

        cv2.circle(debug_image, (detection.cx, detection.cy), detection.radius, (0, 255, 0), 2)
        cv2.circle(debug_image, (detection.cx, detection.cy), 2, (0, 0, 255), 3)
        cv2.putText(
            debug_image,
            f"{idx}:{pred:.2f}",
            (max(0, detection.cx - 34), max(18, detection.cy - detection.radius - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 0),
            2,
            lineType=cv2.LINE_AA,
        )

        results.append(
            {
                "tube_id": idx,
                "center_x": detection.cx,
                "center_y": detection.cy,
                "radius": detection.radius,
                "pred_concentration_ng_ml": pred,
                "roi_path": str(roi_path.resolve()),
            }
        )

    debug_path = artifact_dir / f"{image_path.stem}_hough_predictions.png"
    bgr_to_pil(debug_image).save(debug_path)

    report_rows: List[dict[str, float | int | str]] = []
    for row in results:
        report_rows.append(
            {
                "tube_id": row["tube_id"],
                "center_x": row["center_x"],
                "center_y": row["center_y"],
                "radius": row["radius"],
                "pred_concentration_ng_ml": row["pred_concentration_ng_ml"],
                "roi_path": row["roi_path"],
            }
        )

    save_prediction_report(report_rows, artifact_dir / f"{image_path.stem}_predictions.csv")
    return results
