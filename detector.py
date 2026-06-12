"""
======================================================
detector.py

Phát hiện bảng chứa chữ ký

Chức năng

- Detect table
- Detect 4 corners
- Perspective transform
- Fallback bằng boundingRect

======================================================
"""

from __future__ import annotations

import cv2
import numpy as np

from utils import four_point_transform
from config import DETECTOR_H_RATIO, DETECTOR_V_RATIO

class TableDetector:
    def __init__(self): # type: ignore
        # Sử dụng kernel ngắn hơn (ratio cao hơn) để tránh xóa mất đường kẻ khi ảnh nghiêng
        self.horizontal_ratio = DETECTOR_H_RATIO # type: ignore
        self.vertical_ratio = DETECTOR_V_RATIO # type: ignore
        self.min_area_ratio = 0.01 # type: ignore

    # ==================================================
    def preprocess(
        self,
        image: np.ndarray,
    ) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) # type: ignore
        blur = cv2.GaussianBlur(gray, (5, 5), 0) # type: ignore
        binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] # type: ignore
        kernel = np.ones((3, 3), np.uint8) # type: ignore # Làm dày nét vẽ một chút để bảo vệ đường kẻ khỏi bị morphology xóa mất khi ảnh nghiêng
        binary = cv2.dilate(binary, kernel, iterations=1) # type: ignore # type: ignore
        return binary

    # ==================================================
    def extract_table_mask(
        self,
        binary: np.ndarray,
    ) -> np.ndarray:
        h, w = binary.shape # type: ignore
        # Hàn gắn các đoạn đứt quãng nhỏ trước khi trích xuất dòng
        kernel_close = np.ones((5, 5), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close) # type: ignore # type: ignore
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, w // self.horizontal_ratio), 1)) # type: ignore # type: ignore
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, h // self.vertical_ratio))) # type: ignore # type: ignore
        horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel) # type: ignore # type: ignore
        vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel) # type: ignore # type: ignore
        mask = cv2.add(horizontal, vertical) # type: ignore # type: ignore
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2) # type: ignore # type: ignore
        return mask

    # ==================================================
    def find_table_contour(
        self,
        mask,
    ):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) # type: ignore
        if len(contours) == 0:
            return None
        contours = sorted(contours, key=cv2.contourArea, reverse=True) # type: ignore
        return contours

    # ==================================================
    def choose_table(
        self,
        contours,
        image_shape,
    ):
        H, W = image_shape[:2]
        min_area = H * W * self.min_area_ratio
        margin_limit = min(H, W) * 0.01  # Khử magic number '5'
        valid_candidates = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            
            # Loại bỏ các contour chạm sát mép ảnh dựa trên margin tỉ lệ
            if x < margin_limit or y < margin_limit or (x + w) > W - margin_limit or (y + h) > H - margin_limit:
                if area < H * W * 0.4: # Chỉ cho phép chạm mép nếu nó chiếm > 40% diện tích
                    continue
            if h == 0 or w == 0:
                continue
            aspect_ratio = w / float(h)
            
            if 0.3 < aspect_ratio < 3.0:
                # Hệ thống Scoring thay vì chỉ lấy diện tích
                # Ưu tiên: Diện tích lớn, Gần tâm ảnh, Tỉ lệ khung hình đẹp
                cx, cy = x + w/2, y + h/2
                dist_to_center = np.sqrt((cx - W/2)**2 + (cy - H/2)**2)
                center_score = 1.0 - (dist_to_center / np.sqrt(W**2 + H**2))
                
                fill_score = area / (w * h) # type: ignore # type: ignore
                score = (0.5 * (area / (H * W))) + (0.3 * center_score) + (0.2 * fill_score)
                valid_candidates.append((score, c))
        if valid_candidates:
            # Trả về ứng viên có điểm số cao nhất
            return sorted(valid_candidates, key=lambda x: x[0], reverse=True)[0][1]
        return None

    # ==================================================
    def perspective_if_possible(
        self,
        image,
        contour,
    ):
        if contour is None:
            return None
        peri = cv2.arcLength(contour, True) # type: ignore
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True) # type: ignore
        if len(approx) != 4:
            return None
        pts = np.array([p[0] for p in approx], dtype=np.float32) # type: ignore
        warped = four_point_transform(image, pts)
        return warped

    # ==================================================
    def bounding_crop(
        self,
        image,
        contour,
    ):
        x, y, w, h = cv2.boundingRect(contour) # type: ignore
        return image[y:y + h, x:x + w]

    # ==================================================
    def deskew_crop(
        self,
        image,
        contour,
    ):
        """
        Xoay và cắt bảng dựa trên Minimum Area Rectangle để khử nghiêng (deskew).
        """
        rect = cv2.minAreaRect(contour) # type: ignore
        box = cv2.boxPoints(rect) # type: ignore
        pts = box.astype("float32") # type: ignore
        return four_point_transform(image, pts), box # Sử dụng lại logic four_point_transform để xoay thẳng và crop

    # ==================================================
    def detect(
        self,
        image,
    ):
        binary = self.preprocess(image)
        table_mask = self.extract_table_mask(binary)
        contours = self.find_table_contour(table_mask)
        if contours is None:
            raise RuntimeError("Cannot detect table.")
        table = self.choose_table(contours, image.shape)
        if table is None:
            raise RuntimeError(
                "Không tìm thấy bảng chữ ký hợp lệ. Vui lòng kiểm tra lại độ sáng hoặc căn lề của ảnh quét."
            )
        warped = self.perspective_if_possible(image, table)
        if warped is not None:
            return {
                "table": warped,
                "mask": table_mask,
                "contour": table,
                "method": "perspective",
            }
        # Nếu không tìm thấy 4 góc rõ ràng để dùng Perspective, 
        # sử dụng Deskew để xoay thẳng bảng dựa trên góc nghiêng.
        deskewed, deskew_box = self.deskew_crop(
            image,
            table,
        )
        return {
            "table": deskewed,
            "mask": table_mask,
            "contour": table,
            "deskew_box": deskew_box,
            "method": "deskew",
        }

    # ==================================================
    def debug_draw(
        self,
        image,
        contour,
    ):
        dbg = image.copy() # type: ignore
        cv2.drawContours(dbg, [contour], -1, (0, 255, 0), 3) # type: ignore
        return dbg