from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import cv2
import numpy as np
from PIL import Image

from .common import ImageInput, bgr_to_pil, load_bgr_image


@dataclass
class CircleDetection:
    cx: int
    cy: int
    radius: int
    score: float


class TubeHeadDetector:
    def __init__(
        self,
        dp: float = 1.2,
        min_dist: int = 80,
        param1: int = 120,
        param2: int = 26,
        min_radius: int = 20,
        max_radius: int = 80,
        crop_half_width_scale: float = 1.50,
        crop_top_scale: float = 1.15,
        crop_bottom_scale: float = 6.20,
        body_half_width_scale: float = 0.92,
        body_height_scale: float = 5.40,
        background_fill: tuple[int, int, int] = (245, 242, 235),
    ) -> None:
        self.dp = dp
        self.min_dist = min_dist
        self.param1 = param1
        self.param2 = param2
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.crop_half_width_scale = crop_half_width_scale
        self.crop_top_scale = crop_top_scale
        self.crop_bottom_scale = crop_bottom_scale
        self.body_half_width_scale = body_half_width_scale
        self.body_height_scale = body_height_scale
        self.background_fill = background_fill

    def _preprocess_for_hough(self, bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        gray = cv2.GaussianBlur(gray, (9, 9), 1.6)
        gray = cv2.medianBlur(gray, 5)
        return gray

    def detect_head_circle(self, image: ImageInput) -> CircleDetection:
        bgr = load_bgr_image(image)
        gray = self._preprocess_for_hough(bgr)

        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=self.dp,
            minDist=self.min_dist,
            param1=self.param1,
            param2=self.param2,
            minRadius=self.min_radius,
            maxRadius=self.max_radius,
        )
        if circles is None:
            raise RuntimeError("Failed to detect tube head circle.")

        h, w = gray.shape[:2]
        candidates: List[CircleDetection] = []
        for circle in np.round(circles[0]).astype(int):
            cx, cy, radius = circle.tolist()
            center_bonus = 1.0 - abs(cx - w / 2) / max(w / 2, 1.0)
            top_bonus = 1.0 - max(cy - h * 0.45, 0.0) / max(h * 0.55, 1.0)
            score = radius * 2.0 + center_bonus * 18.0 + top_bonus * 10.0
            candidates.append(CircleDetection(cx=cx, cy=cy, radius=radius, score=score))

        return max(candidates, key=lambda item: item.score)

    def _compute_crop_box(
        self,
        detection: CircleDetection,
        image_shape: tuple[int, int, int],
    ) -> tuple[int, int, int, int]:
        h, w = image_shape[:2]
        half_width = int(round(detection.radius * self.crop_half_width_scale))
        top = int(round(detection.cy - detection.radius * self.crop_top_scale))
        bottom = int(round(detection.cy + detection.radius * self.crop_bottom_scale))

        x1 = max(0, detection.cx - half_width)
        x2 = min(w, detection.cx + half_width)
        y1 = max(0, top)
        y2 = min(h, bottom)

        if x2 <= x1 or y2 <= y1:
            raise RuntimeError("Invalid ROI box generated from circle detection.")

        return x1, y1, x2, y2

    def _build_tube_mask(
        self,
        detection: CircleDetection,
        image_shape: tuple[int, int, int],
    ) -> np.ndarray:
        h, w = image_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        body_half_width = int(round(detection.radius * self.body_half_width_scale))
        body_bottom = int(round(detection.cy + detection.radius * self.body_height_scale))
        body_bottom = min(h - 1, body_bottom)

        cv2.circle(
            mask,
            (detection.cx, detection.cy),
            int(round(detection.radius * 1.05)),
            255,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        cv2.rectangle(
            mask,
            (max(0, detection.cx - body_half_width), max(0, detection.cy)),
            (min(w - 1, detection.cx + body_half_width), body_bottom),
            255,
            thickness=-1,
        )
        return mask

    def standardize_roi(
        self,
        image: ImageInput,
    ) -> tuple[Image.Image, CircleDetection, tuple[int, int, int, int]]:
        bgr = load_bgr_image(image)
        detection = self.detect_head_circle(bgr)
        crop_box = self._compute_crop_box(detection, bgr.shape)
        mask = self._build_tube_mask(detection, bgr.shape)

        standardized = np.full_like(bgr, self.background_fill, dtype=np.uint8)
        standardized[mask > 0] = bgr[mask > 0]

        x1, y1, x2, y2 = crop_box
        crop = standardized[y1:y2, x1:x2]
        return bgr_to_pil(crop), detection, crop_box

    def visualize_detection(self, image: ImageInput) -> Image.Image:
        bgr = load_bgr_image(image)
        detection = self.detect_head_circle(bgr)
        x1, y1, x2, y2 = self._compute_crop_box(detection, bgr.shape)

        debug = bgr.copy()
        cv2.circle(debug, (detection.cx, detection.cy), detection.radius, (0, 255, 0), 2)
        cv2.circle(debug, (detection.cx, detection.cy), 2, (0, 0, 255), 3)
        cv2.rectangle(debug, (x1, y1), (x2, y2), (255, 0, 0), 2)
        return bgr_to_pil(debug)


def detect_multiple_tubes_with_hough(
    image_path: Union[str, Path],
    expected_count: int = 4,
    dp: float = 1.2,
    min_dist: int = 80,
    param1: int = 100,
    param2: int = 20,
    min_radius: int = 30,
    max_radius: int = 90,
) -> List[CircleDetection]:
    bgr = load_bgr_image(image_path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        raise RuntimeError("Failed to detect circles in multi-tube image.")

    detections = [
        CircleDetection(cx=int(round(cx)), cy=int(round(cy)), radius=int(round(radius)), score=float(radius))
        for cx, cy, radius in circles[0]
    ]
    detections = sorted(detections, key=lambda item: (item.cy, item.cx))

    if expected_count > 0 and len(detections) > expected_count:
        detections = detections[:expected_count]

    if not detections:
        return detections

    row_threshold = max(18, int(np.median([item.radius for item in detections]) * 0.6))
    rows: List[List[CircleDetection]] = []
    for detection in detections:
        placed = False
        for row in rows:
            row_y = float(np.mean([item.cy for item in row]))
            if abs(detection.cy - row_y) <= row_threshold:
                row.append(detection)
                placed = True
                break
        if not placed:
            rows.append([detection])

    rows = sorted(rows, key=lambda row: float(np.mean([item.cy for item in row])))
    sorted_detections: List[CircleDetection] = []
    for row in rows:
        sorted_detections.extend(sorted(row, key=lambda item: item.cx))

    return sorted_detections


def crop_tube_roi_from_circle(
    image: ImageInput,
    detection: CircleDetection,
    padding_scale: float = 1.18,
    background_fill: tuple[int, int, int] = (245, 242, 235),
) -> Image.Image:
    bgr = load_bgr_image(image)
    half_span = max(1, int(round(detection.radius * padding_scale)))

    x1 = max(0, detection.cx - half_span)
    y1 = max(0, detection.cy - half_span)
    x2 = min(bgr.shape[1], detection.cx + half_span)
    y2 = min(bgr.shape[0], detection.cy + half_span)

    if x2 <= x1 or y2 <= y1:
        raise RuntimeError("Invalid crop box generated from circle detection.")

    crop = bgr[y1:y2, x1:x2].copy()
    masked_crop = np.full_like(crop, background_fill, dtype=np.uint8)

    local_cx = detection.cx - x1
    local_cy = detection.cy - y1
    local_radius = max(1, int(round(detection.radius * 0.96)))

    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (local_cx, local_cy), local_radius, 255, thickness=-1, lineType=cv2.LINE_AA)
    masked_crop[mask > 0] = crop[mask > 0]
    return bgr_to_pil(masked_crop)


def crop_inner_liquid_roi_from_circle(
    image: ImageInput,
    detection: CircleDetection,
    inner_radius_scale: float = 0.58,
    min_patch_size: int = 40,
) -> Image.Image:
    bgr = load_bgr_image(image)
    half = max(min_patch_size // 2, int(round(detection.radius * inner_radius_scale)))

    x1 = max(0, detection.cx - half)
    y1 = max(0, detection.cy - half)
    x2 = min(bgr.shape[1], detection.cx + half)
    y2 = min(bgr.shape[0], detection.cy + half)

    if x2 <= x1 or y2 <= y1:
        raise RuntimeError("Invalid inner liquid crop generated from circle detection.")

    crop = bgr[y1:y2, x1:x2]
    return bgr_to_pil(crop)


def crop_inner_patch_from_circle(
    image: ImageInput,
    detection: CircleDetection,
    patch_size: int = 36,
) -> Image.Image:
    bgr = load_bgr_image(image)
    half = patch_size // 2
    x1 = max(0, detection.cx - half)
    y1 = max(0, detection.cy - half)
    x2 = min(bgr.shape[1], detection.cx + half)
    y2 = min(bgr.shape[0], detection.cy + half)
    crop = bgr[y1:y2, x1:x2]
    return bgr_to_pil(crop)
