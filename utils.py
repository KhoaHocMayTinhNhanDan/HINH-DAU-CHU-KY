"""
=========================================================
utils.py

Các hàm hỗ trợ:

- merge_close_positions
- remove_duplicate_lines
- find_projection_peaks
- order_points
- four_point_transform
- sort_contours
- draw_lines
- draw_cells

=========================================================
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import List, Tuple

# =========================================================
# Projection utilities
# =========================================================


def merge_close_positions(
    positions: List[int],
    threshold: int = 10,
) -> List[int]:
    """Gom các vị trí gần nhau thành một vị trí. Ví dụ: [98,101,104,312,315] -> [101,313]"""
    if len(positions) == 0:
        return []
    positions = sorted(positions)
    groups = []
    current = [positions[0]]
    for p in positions[1:]:
        if abs(p - current[-1]) <= threshold:
            current.append(p)
        else:
            groups.append(current)
            current = [p]
    groups.append(current)
    result = []
    for g in groups:
        result.append(int(round(np.mean(g))))
    return result


# =========================================================

def remove_duplicate_lines(
    lines: List[int],
    distance: int = 10,  # type: ignore
) -> List[int]:
    """Xóa line trùng. Ví dụ: [100,102,105,400] -> [102,400]"""
    return merge_close_positions(lines, threshold=distance)

# =========================================================


def find_projection_peaks(
    mask: np.ndarray,
    axis: int,
    ratio: float = 0.25,
    min_length: int = 8,
) -> List[int]:
    """Tìm peak theo projection. axis=0: tìm line dọc, axis=1: tìm line ngang"""
    projection = np.sum(mask, axis=axis)
    if projection.max() == 0:
        return []
    threshold = max(10, int(projection.max() * ratio))
    peaks: List[int] = []
    start = None
    for i, value in enumerate(projection):
        if value > threshold:
            if start is None:
                start = i
        else:
            if start is not None:
                if i - start >= min_length:
                    peaks.append((start + i - 1) // 2)
                start = None
    if start is not None:
        if len(projection) - start >= min_length:
            peaks.append(
                (start + len(projection) - 1) // 2
            )
    peaks = merge_close_positions(peaks)
    return peaks


# =========================================================
# Perspective
# =========================================================

def order_points(
    pts: np.ndarray,
) -> np.ndarray:
    """Sắp xếp: TL, TR, BR, BL"""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(
        pts,
        axis=1,
    )
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

# =========================================================


def four_point_transform(
    image: np.ndarray,
    pts: np.ndarray,
):
    """Perspective transform."""
    rect = order_points(pts)
    tl, tr, br, bl = rect
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))
    dst = np.array([[0, 0], [maxWidth - 1, 0], [maxWidth - 1,
                   maxHeight - 1], [0, maxHeight - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped


# =========================================================
# Contours
# =========================================================

def sort_contours(
    contours,
    method="left-to-right",
) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:  # type: ignore
    """Sắp xếp contour."""
    reverse = False
    axis = 0
    if method == "right-to-left":
        reverse = True
    if method == "top-to-bottom":
        axis = 1
    if method == "bottom-to-top":
        axis = 1
        reverse = True
    bounding_boxes = [cv2.boundingRect(c) for c in contours]  # type: ignore
    zipped = list(zip(contours, bounding_boxes))  # type: ignore
    zipped.sort(key=lambda b: b[1][axis], reverse=reverse)  # type: ignore
    contours = [z[0] for z in zipped]  # type: ignore
    boxes = [z[1] for z in zipped]  # type: ignore
    return contours, boxes


# =========================================================
# Debug drawing
# =========================================================

def draw_lines(
    image,
    xs,
    ys,
    color=(0, 255, 0),
):
    img = image.copy()
    h, w = img.shape[:2]
    for x in xs:
        cv2.line(img, (int(x), 0), (int(x), h), color, 2)
    for y in ys:
        cv2.line(img, (0, int(y)), (w, int(y)), color, 2)
    return img

# =========================================================


def draw_cells(
    image,
    cells,
):
    img = image.copy()
    for idx, (x, y, w, h) in enumerate(
        cells,
        start=1,
    ):
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(img, str(idx), (x + 10, y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    return img

# =========================================================
# Ensure border lines


def ensure_border_lines(
    positions,
    maximum,
):
    """Đảm bảo có line đầu và cuối."""
    positions = sorted(positions)
    if len(positions) == 0:
        return [0, maximum]
    if positions[0] > 5:
        positions.insert(0, 0)
    if maximum - positions[-1] > 5:
        positions.append(maximum)
    return positions

# =========================================================


def midpoint(a, b):
    return int(round((a + b) / 2))
