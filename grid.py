"""
=========================================================
grid.py

Detect grid automatically.

Workflow

table image
        │
        ▼
binary
        │
        ▼
horizontal morphology
vertical morphology
        │
        ▼
projection
        │
        ▼
peak detection
        │
        ▼
cluster peaks
        │
        ▼
infer 2 columns
infer 3 rows
        │
        ▼
generate cells

=========================================================
"""

from __future__ import annotations

import cv2
import numpy as np
from config import (DETECTOR_H_RATIO, DETECTOR_V_RATIO, GRID_CLUSTER_DISTANCE,
                    GRID_MIN_LINE_LENGTH, GRID_PROJECTION_RATIO, COLUMN_SEARCH_WINDOW_RATIO,
                    ROW_SEARCH_WINDOW_RATIO)

from itertools import combinations

from utils import ( # type: ignore
    find_projection_peaks,
    ensure_border_lines,
)

# --------------------------------------------------------
# Cluster nearby positions
# --------------------------------------------------------
def cluster_positions(
    positions,
    threshold=12,
):
    """
    Example:
    [3,5,7,401,405,900] -> [5,403,900]
    -->

    [5,403,900]
    """
    if len(positions) == 0:
        return []
    positions = sorted(positions)
    clusters = []
    current = [positions[0]]
    for p in positions[1:]:
        if p - current[-1] <= threshold:
            current.append(p)
        else:
            clusters.append(current)
            current = [p]
    clusters.append(current)
    centers = []
    for c in clusters:
        centers.append(int(round(sum(c) / len(c))))
    return centers

# --------------------------------------------------------
# Score
# --------------------------------------------------------
def score_position(
    value,
    target,
):
    """Higher is better."""
    return -abs(value - target)

# --------------------------------------------------------
# GridDetector
# --------------------------------------------------------
class GridDetector:
    def __init__(self):
        self.horizontal_ratio = DETECTOR_H_RATIO # type: ignore
        self.vertical_ratio = DETECTOR_V_RATIO # type: ignore
        self.cluster_distance = GRID_CLUSTER_DISTANCE # type: ignore
        self.min_line_length = GRID_MIN_LINE_LENGTH # type: ignore
        self.projection_ratio = GRID_PROJECTION_RATIO # type: ignore

    # ----------------------------------------------------
    def preprocess(
        self,
        image,
    ):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        return binary

    # ----------------------------------------------------
    def extract_horizontal(
        self,
        binary,
    ):
        h, w = binary.shape
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, w // self.horizontal_ratio), 1))
        horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        return horizontal

    # ----------------------------------------------------
    def extract_vertical(
        self,
        binary,
    ):
        h, w = binary.shape
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, h // self.vertical_ratio)))
        vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        return vertical
    
    # ----------------------------------------------------
    # Detect vertical line positions
    # ----------------------------------------------------
    def detect_vertical_positions(
        self,
        vertical
    ):
        xs = find_projection_peaks(vertical, axis=0, ratio=self.projection_ratio, min_length=self.min_line_length)
        xs = cluster_positions(xs, threshold=self.cluster_distance) # type: ignore
        xs = ensure_border_lines(xs, vertical.shape[1])
        xs = sorted(xs)
        return xs

    # ----------------------------------------------------
    # Detect horizontal line positions
    # ----------------------------------------------------
    def detect_horizontal_positions(
        self,
        horizontal
    ):
        ys = find_projection_peaks(horizontal, axis=1, ratio=self.projection_ratio, min_length=self.min_line_length)
        ys = cluster_positions(ys, threshold=self.cluster_distance) # type: ignore
        ys = ensure_border_lines(ys, horizontal.shape[0])
        ys = sorted(ys)
        return ys

    # ----------------------------------------------------
    # Infer 2 columns
    # ----------------------------------------------------
    def infer_columns(
        self,
        xs, width
    ):
        """
        Tìm 3 đường dọc. Ưu tiên đường thực tế nếu nằm trong phạm vi cho phép (search window) 
        quanh các vị trí chia đôi lý thuyết.
        """
        xs = cluster_positions(xs, threshold=self.cluster_distance) # type: ignore
        xs = sorted(xs)

        # Biên trái/phải: snap nếu đường thực tế nằm sát mép (10% chiều rộng)
        left = xs[0] if (len(xs) > 0 and xs[0] < width * 0.1) else 0
        right = xs[-1] if (len(xs) > 0 and xs[-1] > width * 0.9) else width

        # Đường giữa: tìm trong khoảng +/- 15% chiều rộng quanh tâm
        target_mid = width / 2 # type: ignore
        search_window = width * COLUMN_SEARCH_WINDOW_RATIO # type: ignore
        
        candidates = [x for x in xs if abs(x - target_mid) < search_window]
        middle = min(candidates, key=lambda x: abs(x - target_mid)) if candidates else target_mid

        return sorted([int(left), int(middle), int(right)])

    # ----------------------------------------------------
    # Infer 3 rows
    # ----------------------------------------------------
    def infer_rows(self, ys, height):
        """
        Tìm 4 đường ngang. Snap vào đường thực tế nếu gần các vị trí chia ba lý thuyết (target).
        Sử dụng cửa sổ tìm kiếm hẹp để tránh bắt nhầm nét chữ ký dài.
        """
        ys = cluster_positions(ys, threshold=self.cluster_distance) # type: ignore
        ys = sorted(ys)

        # Biên trên/dưới: snap nếu nằm sát mép (10% chiều cao)
        top = ys[0] if (len(ys) > 0 and ys[0] < height * 0.1) else 0
        bottom = ys[-1] if (len(ys) > 0 and ys[-1] > height * 0.9) else height

        # Các đường chia 3: tìm trong khoảng +/- 12% chiều cao quanh các mốc 1/3 và 2/3
        target1, target2 = height / 3, 2 * height / 3 # type: ignore
        search_window = height * ROW_SEARCH_WINDOW_RATIO # type: ignore

        c1 = [y for y in ys if abs(y - target1) < search_window]
        row1 = min(c1, key=lambda y: abs(y - target1)) if c1 else target1 # type: ignore

        c2 = [y for y in ys if abs(y - target2) < search_window]
        row2 = min(c2, key=lambda y: abs(y - target2)) if c2 else target2

        return sorted([int(top), int(row1), int(row2), int(bottom)])

    # ----------------------------------------------------
    # Validate grid
    # ----------------------------------------------------
    def validate_grid(
        self,
        xs, ys, width, height,
    ):
        """
        Kiểm tra lưới có hợp lệ hay không. Điều kiện:
        - 3 vertical positions
        - 4 horizontal positions
        - tăng dần
        - cell đủ lớn
        """
        if len(xs) != 3:
            return False
        if len(ys) != 4:
            return False
        xs = sorted(xs)
        ys = sorted(ys)
        if xs[0] < 0:
            return False
        if ys[0] < 0:
            return False
        if xs[-1] > width:
            return False
        if ys[-1] > height:
            return False
        min_cell_width = width * 0.15
        min_cell_height = height * 0.15
        for i in range(2):
            if xs[i + 1] - xs[i] < min_cell_width:
                return False
        for i in range(3):
            if ys[i + 1] - ys[i] < min_cell_height:
                return False
        return True

    # ----------------------------------------------------
    # Generate cells
    # ----------------------------------------------------
    def generate_cells(self, xs, ys):
        """Sinh ra 6 ô: 1 2, 3 4, 5 6"""
        xs = sorted(xs)
        ys = sorted(ys)
        cells = []
        idx = 1
        for r in range(len(ys) - 1):
            for c in range(len(xs) - 1):
                x1 = int(xs[c])
                x2 = int(xs[c + 1])
                y1 = int(ys[r])
                y2 = int(ys[r + 1])
                w = x2 - x1
                h = y2 - y1
                if w <= 5:
                    continue
                if h <= 5:
                    continue
                cells.append({"id": idx, "bbox": (x1, y1, w, h)})
                idx += 1
        return cells

    # ----------------------------------------------------
    # Detect grid
    # ----------------------------------------------------
    def detect(self, image):
        binary = self.preprocess(image)
        horizontal = self.extract_horizontal(binary)
        vertical = self.extract_vertical(binary)
        xs = self.detect_vertical_positions(vertical)
        ys = self.detect_horizontal_positions(horizontal)
        h, w = binary.shape
        xs = self.infer_columns(xs, w)
        ys = self.infer_rows(ys, h)
        cells = self.generate_cells(xs, ys)
        return {"xs": xs, "ys": ys, "cells": cells, "horizontal": horizontal, "vertical": vertical, "binary": binary}

    # ----------------------------------------------------
    # Debug draw
    # ----------------------------------------------------
    def debug_draw(
        self,
        image,
        result,
    ):
        debug = image.copy()
        xs = result["xs"]
        ys = result["ys"]
        H, W = debug.shape[:2]
        for x in xs:
            cv2.line(debug, (int(x), 0), (int(x), H), (0, 255, 0), 2)
        for y in ys:
            cv2.line(debug, (0, int(y)), (W, int(y)), (0, 255, 0), 2)
        for cell in result["cells"]:
            idx = cell["id"]
            x, y, w, h = cell["bbox"]
            cv2.rectangle(debug, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(debug, str(idx), (x + 10, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return debug