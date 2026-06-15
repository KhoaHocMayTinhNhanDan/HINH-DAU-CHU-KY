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
import typing
import numpy as np

from utils import four_point_transform, order_points
from config import DETECTOR_H_RATIO, DETECTOR_V_RATIO


class TableDetector:
    def __init__(self):  # type: ignore
        # Sử dụng kernel ngắn hơn (ratio cao hơn) để tránh xóa mất đường kẻ khi ảnh nghiêng
        self.horizontal_ratio = DETECTOR_H_RATIO  # type: ignore
        self.vertical_ratio = DETECTOR_V_RATIO  # type: ignore
        # Tăng diện tích tối thiểu để loại bỏ các khối văn bản nhỏ (1% diện tích ảnh)
        # self.min_area_ratio = 0.01  # type: ignore
        self.min_area_ratio = 0.02  # type: ignore

    # ==================================================
    def preprocess(
        self,
        image: np.ndarray,
    ) -> typing.Tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Tăng clipLimit từ 2.0 lên 3.0 để kích các nét mờ nhạt
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        binary = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        return gray, binary

    # ==================================================
    def extract_table_mask(
        self,
        binary: np.ndarray,
    ) -> typing.Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = binary.shape

        # Tăng khả năng hàn gắn các nét đứt của bảng mờ trước khi trích xuất
        binary_closed = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))

        horizontal = np.zeros_like(binary)
        # Thêm ratio 100, 120 để bắt các mẩu đường kẻ ngắn/vụn do mờ
        for ratio in [40, 60, 80, 100, 120]:
            h_kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (max(10, w // ratio), 1))
            horizontal = cv2.bitwise_or(horizontal, cv2.morphologyEx(
                binary_closed, cv2.MORPH_OPEN, h_kernel))

        vertical = np.zeros_like(binary)
        for ratio in [40, 60, 80, 100, 120]:
            v_kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (1, max(10, h // ratio)))
            vertical = cv2.bitwise_or(vertical, cv2.morphologyEx(
                binary_closed, cv2.MORPH_OPEN, v_kernel))

        mask = cv2.add(horizontal, vertical)
        # Hàn gắn mask tổng thể mạnh mẽ hơn
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((11, 11), np.uint8))
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

        return mask, horizontal, vertical

    # ==================================================
    def find_table_contour(
        self,
        mask,
    ):
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # type: ignore
        if len(contours) == 0:
            return None
        contours = sorted(contours, key=cv2.contourArea,
                          reverse=True)  # type: ignore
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
                if area < H * W * 0.4:  # Chỉ cho phép chạm mép nếu nó chiếm > 40% diện tích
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

                fill_score = area / (w * h)  # type: ignore # type: ignore
                score = (0.5 * (area / (H * W))) + \
                    (0.3 * center_score) + (0.2 * fill_score)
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
        peri = cv2.arcLength(contour, True)  # type: ignore
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)  # type: ignore
        if len(approx) != 4:
            return None
        pts = np.array([p[0] for p in approx],
                       dtype=np.float32)  # type: ignore
        warped = four_point_transform(image, pts)
        return warped

    # ==================================================
    def bounding_crop(
        self,
        image,
        contour,
    ):
        x, y, w, h = cv2.boundingRect(contour)  # type: ignore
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
        rect = cv2.minAreaRect(contour)  # type: ignore
        (center, size, angle_orig) = rect

        # Đảm bảo bảng luôn ở dạng Landscape (Rộng > Cao)
        width, height = size
        if width < height:
            rect = (center, (height, width), angle_orig - 90)

        box = cv2.boxPoints(rect)  # type: ignore
        pts_ordered = order_points(box.astype("float32"))

        # Tính góc xoay tương tự logic trong detect() để đồng bộ
        dx = pts_ordered[1][0] - pts_ordered[0][0]
        dy = pts_ordered[1][1] - pts_ordered[0][1]
        angle = np.degrees(np.arctan2(dy, dx))

        # Xoay Affine để nhất quán với logic trong detect() và bảo toàn hình học
        (h_img, w_img) = image.shape[:2]
        M = cv2.getRotationMatrix2D((w_img // 2, h_img // 2), angle, 1.0)
        rotated = cv2.warpAffine(
            image, M, (w_img, h_img), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        # Tính toán lại vùng crop sau khi xoay
        ones = np.ones(shape=(len(pts_ordered), 1))
        pts_ones = np.hstack([pts_ordered, ones])
        transformed_pts = M.dot(pts_ones.T).T
        x, y, w_box, h_box = cv2.boundingRect(transformed_pts.astype(np.int32))

        # Kiểm tra biên an toàn khi crop
        y1, y2 = max(0, y), min(h_img, y + h_box)
        x1, x2 = max(0, x), min(w_img, x + w_box)
        warped = rotated[y1:y2, x1:x2]

        return warped, pts_ordered, angle, (x1, y1), rotated

    # ==================================================
    def detect(
        self,
        image,
    ):
        gray_pre, binary = self.preprocess(image)
        table_mask, horiz, vert = self.extract_table_mask(binary)

        res = {
            "table": None,
            "mask": table_mask,
            "gray_pre": gray_pre,
            "binary": binary,
            "horizontal": horiz,
            "vertical": vert,
            "contour": None,
            "method": None,
            "points": None,
            "angle": 0.0,
            "table_offset": (0, 0),
            "rotated": None
        }

        contours = self.find_table_contour(table_mask)
        if contours is None:
            return res
        table = self.choose_table(contours, image.shape)
        if table is None:
            return res

        res["contour"] = table

        # Chiến lược mới: Ưu tiên lấy góc từ 4 đỉnh (Perspective corners)
        # nhưng chỉ thực hiện xoay Affine để bảo toàn hình học chữ ký.
        peri = cv2.arcLength(table, True)
        approx = cv2.approxPolyDP(table, 0.02 * peri, True)

        if len(approx) == 4:
            pts = np.array([p[0] for p in approx], dtype=np.float32)
            pts_ordered = order_points(pts)

            # Tính góc xoay dựa trên cạnh trên của bảng (điểm 0 đến điểm 1)
            dx = pts_ordered[1][0] - pts_ordered[0][0]
            dy = pts_ordered[1][1] - pts_ordered[0][1]
            angle = np.degrees(np.arctan2(dy, dx))

            # Xoay ảnh gốc để làm thẳng bảng (Affine rotation - không méo hình)
            (h_img, w_img) = image.shape[:2]
            M = cv2.getRotationMatrix2D((w_img // 2, h_img // 2), angle, 1.0)
            rotated = cv2.warpAffine(
                image, M, (w_img, h_img), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

            # Tính toán vị trí mới của bảng sau khi xoay để crop
            ones = np.ones(shape=(len(pts_ordered), 1))
            pts_ones = np.hstack([pts_ordered, ones])
            transformed_pts = M.dot(pts_ones.T).T
            x, y, w_box, h_box = cv2.boundingRect(
                transformed_pts.astype(np.int32))

            # Kiểm tra biên an toàn khi crop để tránh lỗi index ngoài phạm vi ảnh
            y1, y2 = max(0, y), min(h_img, y + h_box)
            x1, x2 = max(0, x), min(w_img, x + w_box)

            res["table"] = rotated[y1:y2, x1:x2]
            res["points"] = pts_ordered
            res["angle"] = angle
            res["table_offset"] = (x1, y1)
            res["rotated"] = rotated
            res["method"] = "deskew_from_corners"
            return res

        # Fallback: Nếu không tìm thấy 4 góc rõ ràng, dùng minAreaRect (Deskew truyền thống)
        deskewed, deskew_box, angle, offset, rotated_full = self.deskew_crop(
            image,
            table,
        )
        res["table"] = deskewed
        res["deskew_box"] = deskew_box
        res["points"] = deskew_box
        res["angle"] = angle
        res["table_offset"] = offset
        res["rotated"] = rotated_full
        res["method"] = "deskew"
        return res

    # ==================================================
    def debug_draw(
        self,
        image,
        contour,
    ):
        dbg = image.copy()  # type: ignore
        cv2.drawContours(dbg, [contour], -1, (0, 255, 0), 3)  # type: ignore
        return dbg
