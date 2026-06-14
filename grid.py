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
                    GRID_MIN_LINE_LENGTH, GRID_PROJECTION_RATIO,
                    COLUMN_SEARCH_WINDOW_RATIO, ROW_SEARCH_WINDOW_RATIO)

from itertools import combinations

from utils import (  # type: ignore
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
# GridDetector
# --------------------------------------------------------


class GridDetector:
    def __init__(self):
        self.horizontal_ratio = DETECTOR_H_RATIO  # type: ignore
        self.vertical_ratio = DETECTOR_V_RATIO  # type: ignore
        self.cluster_distance = GRID_CLUSTER_DISTANCE  # type: ignore
        self.min_line_length = GRID_MIN_LINE_LENGTH  # type: ignore
        self.projection_ratio = GRID_PROJECTION_RATIO  # type: ignore

    # ----------------------------------------------------
    def preprocess(
        self,
        image,
    ):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Cải tiến số 1: Đồng bộ CLAHE cho GridDetector
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        binary = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

        return binary

    # ----------------------------------------------------
    def extract_horizontal(self, binary):
        """
        Sử dụng Multi-scale morphology để bắt được cả đường kẻ mảnh, 
        đứt đoạn hoặc nhạt sau khi đã deskew.
        """
        h, w = binary.shape
        # Cải tiến: CLOSE trước OPEN để nối các đoạn đứt quãng của line mờ trước khi trích xuất
        binary_closed = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        horizontal = np.zeros_like(binary)

        # Kết hợp nhiều kích thước kernel (từ dài đến ngắn)
        # Ratio 40: bắt dòng dài rõ, 80: bắt dòng mờ/đứt
        for ratio in [40, 60, 80]:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (max(10, w // ratio), 1))
            # Dùng OPEN để trích xuất line
            line_mask = cv2.morphologyEx(binary_closed, cv2.MORPH_OPEN, kernel)
            horizontal = cv2.bitwise_or(horizontal, line_mask)

        # Hậu xử lý để làm mịn đường kẻ trước khi tính projection
        horizontal = cv2.morphologyEx(
            horizontal, cv2.MORPH_CLOSE, np.ones((1, 15), np.uint8))
        return horizontal

    # ----------------------------------------------------
    def extract_vertical(self, binary):
        """
        Tương tự cho đường dọc.
        """
        h, w = binary.shape
        # Cải tiến: CLOSE trước OPEN
        binary_closed = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        vertical = np.zeros_like(binary)

        for ratio in [40, 60, 80]:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (1, max(10, h // ratio)))
            line_mask = cv2.morphologyEx(binary_closed, cv2.MORPH_OPEN, kernel)
            vertical = cv2.bitwise_or(vertical, line_mask)

        vertical = cv2.morphologyEx(
            vertical, cv2.MORPH_CLOSE, np.ones((15, 1), np.uint8))
        return vertical

    # ----------------------------------------------------
    # Infer 2 columns
    # ----------------------------------------------------
    def infer_columns(self, xs, width):
        """
        Xác định 3 đường dọc dựa trên template [0, 0.5, 1.0] và 'snap' vào peak thật.
        """
        targets = [0, width / 2, width]
        search_window = width * COLUMN_SEARCH_WINDOW_RATIO

        best_xs = []
        for target in targets:
            # Tìm các peak thật nằm trong cửa sổ tìm kiếm quanh vị trí lý thuyết
            candidates = [x for x in xs if abs(x - target) < search_window]
            if candidates:
                # Chọn peak gần vị trí lý thuyết nhất
                best_x = min(candidates, key=lambda x: abs(x - target))
                best_xs.append(int(best_x))
            else:
                # Nếu không thấy đường thật, sử dụng vị trí lý thuyết
                best_xs.append(int(round(target)))

        return sorted(list(set(best_xs)))

    # ----------------------------------------------------
    # Infer 3 rows
    # ----------------------------------------------------
    def infer_rows(self, ys, height):
        """
        Xác định 4 đường ngang dựa trên template [0, 1/3, 2/3, 1.0] và 'snap' vào peak thật.
        """
        targets = [0, height / 3, 2 * height / 3, height]
        search_window = height * ROW_SEARCH_WINDOW_RATIO

        best_ys = []
        for target in targets:
            candidates = [y for y in ys if abs(y - target) < search_window]
            if candidates:
                best_y = min(candidates, key=lambda y: abs(y - target))
                best_ys.append(int(best_y))
            else:
                best_ys.append(int(round(target)))

        return sorted(list(set(best_ys)))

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

        h, w = binary.shape

        # 1. Tìm tất cả các peaks tiềm năng từ projection sau morphology
        raw_xs = find_projection_peaks(
            vertical, axis=0, ratio=self.projection_ratio, min_length=self.min_line_length)
        raw_xs = cluster_positions(raw_xs, threshold=self.cluster_distance)

        raw_ys = find_projection_peaks(
            horizontal, axis=1, ratio=self.projection_ratio, min_length=self.min_line_length)
        raw_ys = cluster_positions(raw_ys, threshold=self.cluster_distance)

        # 2. Suy luận 2 cột, 3 hàng (khung cố định) và "snap" nhẹ vào các peak thật
        xs = self.infer_columns(raw_xs, w)
        ys = self.infer_rows(raw_ys, h)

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
            cv2.putText(debug, str(idx), (x + 10, y + 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return debug
