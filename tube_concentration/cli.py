from __future__ import annotations

import argparse
from pathlib import Path

from .workflows import predict_multi_tube_image, train_real_roi_dataset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        add_help=False,
        description="试管液体浓度检测命令行入口。",
    )
    parser.add_argument("--predict-multi", type=str)
    parser.add_argument("--train-real", action="store_true")
    parser.add_argument(
        "--model-path",
        type=str,
        default="artifacts/real_roi/concentration_regressor.pkl",
    )
    parser.add_argument(
        "--artifact-dir",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=36,
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--labels-csv",
        type=str,
        default="data/labels.csv",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="data",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.predict_multi:
        artifact_dir = args.artifact_dir or "artifacts/multi_tube_predict"
        results = predict_multi_tube_image(
            image_path=args.predict_multi,
            model_path=args.model_path,
            artifact_dir=artifact_dir,
            patch_size=args.patch_size,
            expected_count=args.expected_count,
        )
        print(f"[Info] input image: {Path(args.predict_multi).resolve()}")
        print(f"[Info] artifact dir: {Path(artifact_dir).resolve()}")
        for row in results:
            print(
                f"[Result] tube_{row['tube_id']}: "
                f"{float(row['pred_concentration_ng_ml']):.4f} ng/mL "
                f"(center=({row['center_x']},{row['center_y']}), r={row['radius']})"
            )
        return

    labels_csv_path = Path(args.labels_csv)
    dataset_root = Path(args.dataset_root)
    artifact_dir = args.artifact_dir or "artifacts/real_roi"

    if args.train_real or labels_csv_path.exists():
        train_real_roi_dataset(
            labels_csv_path=labels_csv_path,
            dataset_root=dataset_root,
            artifact_dir=artifact_dir,
        )
        return

    raise FileNotFoundError(f"Missing labels csv: {labels_csv_path.resolve()}")
