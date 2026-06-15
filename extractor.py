"""
=========================================================

extractor.py

Signature extraction

Pipeline

cell
    │
    ▼
preprocess
    │
    ▼
build mask
    │
    ▼
remove table lines
    │
    ▼
remove noise
    │
    ▼
connected components
      │
      ▼
lọc theo diện tích, tỉ lệ
      │
      ▼
union nearby components
      │
      ▼
crop
      │
    ▼
signature

=========================================================
"""

from __future__ import annotations

import os
import cv2
import numpy as np

from config import (
    PADDING,
    MIN_SIGNATURE_AREA,
    EXTRACTOR_H_RATIO,
    EXTRACTOR_V_RATIO,
    TOP_CUT_RATIO,
    BOTTOM_CUT_RATIO,
    LEFT_CUT_RATIO,
    RIGHT_CUT_RATIO,
    SIGNATURE_MERGE_DISTANCE_RATIO,
    SIGNATURE_MERGE_X_WEIGHT,
    SIGNATURE_MERGE_Y_WEIGHT,
    DEBUG_MODE
)


def get_distance(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # Tính khoảng cách ngắn nhất giữa các mép của 2 hình chữ nhật (edge-to-edge)
    # Nếu 2 hình chữ nhật giao nhau hoặc chạm nhau, dx và dy sẽ bằng 0
    dx = max(0, abs((x1 + w1 / 2) - (x2 + w2 / 2)) - (w1 + w2) / 2)
    dy = max(0, abs((y1 + h1 / 2) - (y2 + h2 / 2)) - (h1 + h2) / 2)

    return np.sqrt((dx * SIGNATURE_MERGE_X_WEIGHT)**2 + (dy * SIGNATURE_MERGE_Y_WEIGHT)**2)


class SignatureExtractor:
    def __init__(self):
        # HSV range cho mực xanh
        self.lower_blue = np.array([90, 40, 40], dtype=np.uint8)
        self.upper_blue = np.array([150, 255, 255], dtype=np.uint8)

        # HSV range cho mực đỏ (nằm ở 2 đầu dải Hue)
        self.lower_red1 = np.array([0, 40, 40], dtype=np.uint8)
        self.upper_red1 = np.array([10, 255, 255], dtype=np.uint8)
        self.lower_red2 = np.array([160, 40, 40], dtype=np.uint8)
        self.upper_red2 = np.array([180, 255, 255], dtype=np.uint8)

        # padding khi crop
        self.padding = PADDING
        # diện tích nhỏ nhất
        self.min_area = MIN_SIGNATURE_AREA
        # morphology kernel ratio
        self.horizontal_ratio = EXTRACTOR_H_RATIO
        self.vertical_ratio = EXTRACTOR_V_RATIO

        # nếu ít pixel xanh thì coi là chữ ký đen
        self.blue_threshold = 50

    # --------------------------------------------------

    def preprocess(
        self,
        image,
    ):
        """
        Return

        hsv
        gray
        blur
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        return {
            "hsv": hsv,
            "gray": gray,
            "blur": blur,
        }

    # --------------------------------------------------

    def build_mask(
        self,
        image,
    ):
        """
        Build foreground mask.

        Strategy

        OTSU

        +

        blue ink detection
        """
        data = self.preprocess(image)
        hsv = data["hsv"]
        blur = data["blur"]

        _, mask_gray = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Nhận diện màu xanh
        mask_blue = cv2.inRange(hsv, self.lower_blue, self.upper_blue)

        # Nhận diện màu đỏ (kết hợp 2 dải)
        mask_red1 = cv2.inRange(hsv, self.lower_red1, self.upper_red1)
        mask_red2 = cv2.inRange(hsv, self.lower_red2, self.upper_red2)
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)

        # Kết hợp các loại mực màu (Xanh + Đỏ)
        mask_color = cv2.bitwise_or(mask_blue, mask_red)

        # Nếu phát hiện có mực màu đủ rõ, ưu tiên gộp nó với mask nhị phân
        if cv2.countNonZero(mask_color) > self.blue_threshold:
            mask = cv2.bitwise_or(mask_gray, mask_color)
        else:
            mask = mask_gray.copy()

        return {
            "mask": mask,
            "mask_gray": mask_gray,
            "mask_blue": mask_blue,
            "mask_red": mask_red,
            "hsv": hsv,
            "gray": data["gray"],
        }

    # --------------------------------------------------
    # Remove table lines
    # --------------------------------------------------

    def remove_table_lines(
        self,
        image,
        mask,
    ):
        """
        Loại bỏ các đường kẻ ngang và dọc của bảng.
        """
        h, w = image.shape[:2]

        h_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (max(10, w // self.horizontal_ratio), 1))
        v_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, max(10, h // self.vertical_ratio)))

        horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, h_kernel)
        vertical = cv2.morphologyEx(mask, cv2.MORPH_OPEN, v_kernel)

        lines = cv2.bitwise_or(horizontal, vertical)
        cleaned = cv2.subtract(mask, lines)

        return {
            "mask": cleaned,
            "lines": lines,
            "horizontal": horizontal,
            "vertical": vertical,
        }

    # --------------------------------------------------
    # Remove noise
    # --------------------------------------------------

    def remove_noise(
        self,
        mask,
    ):
        """
        Làm sạch nhiễu nhỏ.
        """
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        cleaned = cv2.dilate(cleaned, kernel, iterations=1)
        # Tăng iterations để các nét mảnh và gần nhau tự động "dính" lại trước khi detect
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        cleaned = cv2.dilate(cleaned, kernel, iterations=2)
        cleaned = cv2.erode(cleaned, kernel, iterations=1)
        return cleaned

    # --------------------------------------------------
    # Connected Component Analysis V2
    # --------------------------------------------------

    def analyze_components(self, mask, image_shape, cell_id=None, image=None):
        """
        Phân tích thành phần liên thông, loại bỏ vùng biên nhiễu và lọc đối tượng theo hình học.
        """
        H, W = image_shape[:2]

        # 1. "Cắt bỏ" các vùng biên (Top, Bottom, Left, Right) dựa trên tỉ lệ cấu hình.
        # Bước này xóa bỏ hoàn toàn dữ liệu trong các vùng chứa nhãn in sẵn (label)
        # hoặc đường kẻ khung bảng, giúp bộ lọc phía sau không bị nhiễu.
        y_top_limit = int(H * TOP_CUT_RATIO)
        y_bottom_limit = int(H * (1 - BOTTOM_CUT_RATIO))
        x_left_limit = int(W * LEFT_CUT_RATIO)
        x_right_limit = int(W * (1 - RIGHT_CUT_RATIO))

        analysis_mask = mask.copy()

        # Apply cuts
        analysis_mask[0:y_top_limit, :] = 0  # Top cut
        analysis_mask[y_bottom_limit:H, :] = 0  # Bottom cut
        analysis_mask[:, 0:x_left_limit] = 0  # Left cut
        analysis_mask[:, x_right_limit:W] = 0  # Right cut

        # 2. Tìm kiếm các thành phần liên thông (Connected Components)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            analysis_mask, connectivity=8
        )

        debug_label_mask = None
        if cell_id is not None and image is not None:
            debug_label_mask = image.copy()
            overlay = debug_label_mask.copy()

            # Draw top cut overlay
            if y_top_limit > 0:
                cv2.rectangle(overlay, (0, 0), (W, y_top_limit),
                              (128, 128, 128), -1)
                cv2.line(debug_label_mask, (0, y_top_limit),
                         (W, y_top_limit), (255, 0, 255), 2)

            # Draw bottom cut overlay
            if y_bottom_limit < H:
                cv2.rectangle(overlay, (0, y_bottom_limit),
                              (W, H), (128, 128, 128), -1)
                cv2.line(debug_label_mask, (0, y_bottom_limit),
                         (W, y_bottom_limit), (255, 0, 255), 2)

            # Draw left cut overlay
            if x_left_limit > 0:
                cv2.rectangle(overlay, (0, 0), (x_left_limit, H),
                              (128, 128, 128), -1)
                cv2.line(debug_label_mask, (x_left_limit, 0),
                         (x_left_limit, H), (255, 0, 255), 2)

            # Draw right cut overlay
            if x_right_limit < W:
                cv2.rectangle(overlay, (x_right_limit, 0),
                              (W, H), (128, 128, 128), -1)
                cv2.line(debug_label_mask, (x_right_limit, 0),
                         (x_right_limit, H), (255, 0, 255), 2)

            cv2.addWeighted(overlay, 0.4, debug_label_mask,
                            0.6, 0, debug_label_mask)

        valid_components = []

        # 3. Lọc và phân loại các thành phần liên thông
        for i in range(1, num_labels):
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]

            # 3.1. Lọc theo diện tích tối thiểu
            if area < self.min_area:
                continue

            # Nếu component vượt qua bước lọc diện tích, vẽ khung xanh để debug
            if debug_label_mask is not None:
                cv2.rectangle(debug_label_mask, (x, y),
                              (x + w, y + h), (0, 255, 0), 2)

            # 3.2. Lọc theo tỉ lệ khung hình (Aspect Ratio)
            # Giúp loại bỏ các đoạn đường kẻ bảng còn sót lại hoặc các nét mực mảnh không hợp lệ.
            aspect_ratio = h / float(w) if w > 0 else 0
            # Nếu là dải dọc (w quá bé) hoặc dải ngang (h quá bé)
            if aspect_ratio > 5.0 or aspect_ratio < 0.2:
                # Nới lỏng ngưỡng chiều ngang: Chỉ coi là đường kẻ nếu dài hơn 90% chiều rộng ô
                # Đường kẻ dọc (dải dọc) vẫn giữ mức 50% vì chữ ký ít khi cao quá khổ (tránh xóa nhầm chữ ký cao)
                if h > H * 0.5 or w > W * 0.9:
                    continue
                # Giảm ngưỡng diện tích tối thiểu cho các nét mảnh ngang để tránh mất nét gạch chân (nếu chúng rất mảnh)
                if area < 50:
                    continue

            valid_components.append({
                "bbox": (x, y, w, h),
                "area": area,
                "center": centroids[i]
            })

        return valid_components, debug_label_mask

    def merge_nearby_components(self, components, image_shape):
        """
        Gộp các thành phần ở gần nhau để tạo thành bbox chữ ký hoàn chỉnh.
        """
        if not components:
            return None

        # Sắp xếp theo diện tích giảm dần để tìm "lõi" chữ ký
        components.sort(key=lambda x: x["area"], reverse=True)
        H, W = image_shape[:2]
        cx_cell, cy_cell = W / 2, H / 2
        # Khoảng cách tối đa từ tâm đến góc để chuẩn hóa
        max_dist = np.sqrt(cx_cell**2 + cy_cell**2)

        def get_component_score(comp):
            cx, cy = comp["center"]
            # Tính khoảng cách từ tâm component đến tâm ô
            dist = np.sqrt((cx - cx_cell)**2 + (cy - cy_cell)**2)
            # center_factor càng cao khi càng gần tâm (1.0 ở tâm, 0.0 ở góc)
            center_factor = 1.0 - (dist / max_dist)
            # Score kết hợp diện tích và vị trí (ưu tiên vị trí bằng cách dùng bình phương)
            return comp["area"] * (center_factor ** 2)

        # Sắp xếp để tìm "lõi" chữ ký dựa trên điểm số tổng hợp
        components.sort(key=get_component_score, reverse=True)

        main_comp = components[0]
        signature_indices = [0]

        # Ngưỡng khoảng cách gộp lấy từ config
        dist_threshold = image_shape[1] * SIGNATURE_MERGE_DISTANCE_RATIO

        for i in range(1, len(components)):
            dist = get_distance(main_comp["bbox"], components[i]["bbox"])
            if dist < dist_threshold:
                signature_indices.append(i)

        # Tính bbox bao phủ
        xs, ys, xes, yes = [], [], [], []
        for idx in signature_indices:
            x, y, w, h = components[idx]["bbox"]
            xs.append(x)
            ys.append(y)
            xes.append(x + w)
            yes.append(y + h)

        x1, y1 = min(xs), min(ys)
        x2, y2 = max(xes), max(yes)

        return (int(x1), int(y1), int(x2 - x1), int(y2 - y1))

    # --------------------------------------------------
    # Crop
    # --------------------------------------------------

    def crop(
        self,
        image,
        bbox,
    ):
        """
        Crop với padding.
        """

        if bbox is None:
            return None

        x, y, w, h = bbox

        pad = self.padding

        H, W = image.shape[:2]

        x1 = max(0, x - pad)
        y1 = max(0, y - pad)

        x2 = min(W, x + w + pad)
        y2 = min(H, y + h + pad)

        return image[
            y1:y2,
            x1:x2,
        ]

    # --------------------------------------------------
    # Extract
    # --------------------------------------------------

    def extract(
        self,
        image,  # Thêm tham số cell_id để đặt tên file debug
        cell_id=None,
        # Tọa độ của ô trong 'image' (nếu 'image' là ảnh lớn như trang giấy)
        cell_bbox=None,
    ):
        """
        API chính.
        """
        # Nếu có cell_bbox, ta trích xuất ROI để phân tích nhưng giữ image gốc để crop cuối cùng
        if cell_bbox is not None:
            cx, cy, cw, ch = cell_bbox
            roi = image[cy:cy+ch, cx:cx+cw]
        else:
            roi = image

        data = self.build_mask(roi)
        mask = data["mask"]
        result = self.remove_table_lines(roi, mask)
        cleaned = self.remove_noise(result["mask"])

        components, debug_comp = self.analyze_components(
            cleaned, roi.shape, cell_id=cell_id, image=roi)
        bbox = self.merge_nearby_components(components, roi.shape)

        if bbox is None:
            return {"signature": None, "bbox": None, "mask": cleaned, "debug_components": debug_comp}

        # Bước quan trọng: Nếu có context ảnh lớn, ta tính toán lại tọa độ để crop có PADDING thực thụ
        if cell_bbox is not None:
            sx, sy, sw, sh = bbox
            # Chuyển tọa độ signature từ relative sang tuyệt đối trong ảnh lớn
            global_bbox = (cx + sx, cy + sy, sw, sh)
            signature = self.crop(image, global_bbox)
        else:
            signature = self.crop(roi, bbox)

        return {
            "signature": signature,
            "bbox": bbox,  # Trả về bbox tương đối với ô để phục vụ vẽ debug
            "mask": cleaned,
            "debug_components": debug_comp
        }

    # --------------------------------------------------
    # Debug
    # --------------------------------------------------

    def debug_draw(
        self,
        image,
        result,
    ):
        """
        Vẽ bbox lên ảnh debug.
        """
        debug = image.copy()
        if result["bbox"] is None:
            return debug

        x, y, w, h = result["bbox"]
        cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 0, 255), 2)
        return debug
