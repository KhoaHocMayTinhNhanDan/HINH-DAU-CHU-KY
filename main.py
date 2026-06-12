from pathlib import Path
import numpy as np
import cv2

from detector import TableDetector
from grid import GridDetector
from extractor import SignatureExtractor
from config import (DEBUG_MODE, TOP_CUT_RATIO, BOTTOM_CUT_RATIO,
                    LEFT_CUT_RATIO, RIGHT_CUT_RATIO)

import os


def rectify_document(image, contour):
    """
    Xoay thẳng toàn bộ trang tài liệu dựa trên contour của bảng.
    """
    rect = cv2.minAreaRect(contour)
    (center, size, angle) = rect

    if size[0] < size[1]:
        actual_angle = angle
    else:
        actual_angle = angle + 90

    (h_orig, w_orig) = image.shape[:2]
    M_rot = cv2.getRotationMatrix2D(
        (w_orig // 2, h_orig // 2), actual_angle, 1.0)

    cos = np.abs(M_rot[0, 0])
    sin = np.abs(M_rot[0, 1])
    new_w = int((h_orig * sin) + (w_orig * cos))
    new_h = int((h_orig * cos) + (w_orig * sin))
    M_rot[0, 2] += (new_w / 2) - (w_orig // 2)
    M_rot[1, 2] += (new_h / 2) - (h_orig // 2)

    rectified = cv2.warpAffine(image, M_rot, (new_w, new_h),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rectified, M_rot


def process_signature_extraction(image_path):
    """
    Hàm xử lý lõi: Nhận path, trả về dictionary kết quả. 
    Không thực hiện lưu file trong này.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise RuntimeError(f"Cannot read image at {image_path}")

    detector = TableDetector()
    det_res = detector.detect(image)
    table = det_res["table"]

    grid = GridDetector()
    grid_res = grid.detect(table)

    extractor = SignatureExtractor()
    results = {
        "signatures": [],
        "debug_data": {
            "original_image": image,
            "table_image": table,
            "detector_result": det_res,
            "grid_result": grid_res,
            "cell_debugs": {}
        }
    }

    for cell in grid_res["cells"]:
        idx = cell["id"]
        x, y, w, h = cell["bbox"]
        roi = table[y:y+h, x:x+w]

        ext_res = extractor.extract(roi, cell_id=idx)

        results["signatures"].append({
            "id": idx,
            "image": ext_res["signature"],
            "bbox": ext_res["bbox"],
            "cell_bbox": cell["bbox"]
        })

        if DEBUG_MODE:
            results["debug_data"]["cell_debugs"][idx] = ext_res["debug_components"]

    return results


def save_results(results, output_path, result_prefix="", debug_prefix=""):
    """
    Hàm thực hiện I/O: Lưu ảnh kết quả và ảnh debug.
    """
    os.makedirs(output_path, exist_ok=True)

    debug_data = results["debug_data"]
    image = debug_data["original_image"]
    table = debug_data["table_image"]
    det_res = debug_data["detector_result"]
    grid_res = debug_data["grid_result"]

    # 1. Lưu các chữ ký trích xuất được
    for item in results["signatures"]:
        if item["image"] is not None:
            cv2.imwrite(os.path.join(
                output_path, f"{result_prefix}result_signature_{item['id']}.png"), item["image"])

    # 2. Xử lý ảnh Debug nếu chế độ DEBUG_MODE bật
    if DEBUG_MODE:
        # --- Step 1: Phát hiện bảng trên ảnh gốc ---
        debug_orig = image.copy()
        box = det_res.get("deskew_box", det_res["contour"]).astype(np.int32)
        cv2.drawContours(debug_orig, [box], 0, (0, 0, 255), 8)
        cv2.putText(debug_orig, "STEP 1: Table Detection", (box[0][0], max(50, box[0][1] - 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
        cv2.imwrite(os.path.join(
            output_path, f"{debug_prefix}debug_step1_table_detection.jpg"), debug_orig)

        # --- Step 2: Xoay thẳng trang tài liệu (Deskew/Rectify) ---
        rectified, M_rot = rectify_document(image, det_res["contour"])
        # Vẽ lưới tham chiếu mỏng để kiểm tra độ thẳng
        h_r, w_r = rectified.shape[:2]
        for y_coord in range(0, h_r, 100):
            cv2.line(rectified, (0, y_coord),
                     (w_r, y_coord), (210, 210, 210), 1)

        # Ánh xạ vùng bảng sang tọa độ mới để vẽ minh họa
        pts = box.reshape(-1, 1, 2).astype(np.float32)
        transformed_pts = cv2.transform(pts, M_rot)
        cv2.drawContours(
            rectified, [transformed_pts.astype(np.int32)], -1, (0, 0, 255), 4)
        cv2.putText(rectified, "STEP 2: Rectified Page", (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)

        cv2.imwrite(os.path.join(
            output_path, f"{debug_prefix}debug_step2_page_rectification.jpg"), rectified)

        # --- Step 3: Phân tích lưới (Grid) trên bảng đã cắt ---
        debug_table = table.copy()
        cv2.putText(debug_table, "STEP 3: Grid & Result detection", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)
        for item in results["signatures"]:
            x, y, w, h = item["cell_bbox"]
            # Màu xanh lá (Green) cho Grid
            cv2.rectangle(debug_table, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.putText(debug_table, f"Cell {item['id']}", (x + 10, y + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 180, 0), 2)

            if item["bbox"] is not None:
                sx, sy, sw, sh = item["bbox"]
                # Màu xanh dương (Blue) cho Signature Box như yêu cầu
                cv2.rectangle(debug_table, (x + sx, y + sy),
                              (x + sx + sw, y + sy + sh), (255, 0, 0), 5)
        cv2.imwrite(os.path.join(
            output_path, f"{debug_prefix}debug_step3_grid_summary.jpg"), debug_table)

        # --- Step 4: Chi tiết trích xuất từng ô (Mask loại bỏ label) ---
        for idx, mask_img in debug_data["cell_debugs"].items():
            if mask_img is not None:
                cv2.imwrite(os.path.join(
                    output_path, f"{debug_prefix}debug_step4_cell_{idx}_extraction.jpg"), mask_img)


def process_image_get_all_result(image_path, output_dir="output"):
    """
    Hàm wrapper duy trì interface cũ nhưng đã được refactor bên trong.
    """
    try:
        results = process_signature_extraction(image_path)

        # result_prefix lấy từ tên file gốc, debug_prefix để trống
        res_prefix = Path(image_path).stem + "_"
        save_results(results, output_dir,
                     result_prefix=res_prefix, debug_prefix="")
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        raise

    print("Done")


def process_image_get_one_result(image_path, output_dir="output"):
    """
    Hàm wrapper để chỉ lấy một kết quả chữ ký đầu tiên (nếu có).
    Trả về ảnh chữ ký hoặc None nếu không tìm thấy.
    """
    try:
        results = process_signature_extraction(image_path)
        if DEBUG_MODE:
            print(
                f"\n--- Evaluating signature quality for: {Path(image_path).name} ---")

        def is_good_signature(sig):
            """Kiểm tra chữ ký có bị chạm mép dẫn đến thiếu nét không."""
            if sig["image"] is None or sig["bbox"] is None:
                if DEBUG_MODE:
                    print(f"  - Cell {sig['id']}: Empty")
                return False

            sx, sy, sw, sh = sig["bbox"]
            _, _, cell_w, cell_h = sig["cell_bbox"]

            # Xác định các biên an toàn dựa trên tỉ lệ cắt trong config
            # Nếu tọa độ chữ ký chạm sát các biên này, nghĩa là nét ký có thể đã bị cắt bỏ
            buffer = 3  # pixel
            l_bound = int(cell_w * LEFT_CUT_RATIO) + buffer
            r_bound = int(cell_w * (1 - RIGHT_CUT_RATIO)) - buffer
            t_bound = int(cell_h * TOP_CUT_RATIO) + buffer
            b_bound = int(cell_h * (1 - BOTTOM_CUT_RATIO)) - buffer

            # Kiểm tra cụ thể từng mép
            touches = []
            if sx <= l_bound:
                touches.append("Left")
            if (sx + sw) >= r_bound:
                touches.append("Right")
            if sy <= t_bound:
                touches.append("Top")
            if (sy + sh) >= b_bound:
                touches.append("Bottom")

            if DEBUG_MODE:
                if not touches:
                    print(f"  - Cell {sig['id']}: [OK] No edges touched")
                else:
                    print(
                        f"  - Cell {sig['id']}: [TOUCHED] {', '.join(touches)}")

            # Trả về True nếu không chạm mép nào
            return len(touches) == 0

        # Ưu tiên tìm chữ ký đầu tiên đạt tiêu chuẩn "không chạm mép"
        # Sử dụng list comprehension thay vì generator để in log cho toàn bộ các ô
        good_sigs = [s for s in results["signatures"] if is_good_signature(s)]
        first_sig = good_sigs[0] if good_sigs else None

        # Fallback: Nếu không tìm thấy chữ ký nào hoàn hảo, lấy chữ ký đầu tiên có ảnh (dù có thể bị chạm mép)
        if first_sig is None:
            if DEBUG_MODE:
                print(
                    "  -> No perfect signature found. Falling back to first available image.")
            first_sig = next(
                (s for s in results["signatures"] if s["image"] is not None), None)

        if first_sig and DEBUG_MODE:
            print(
                f"  -> Selected Cell {first_sig['id']} as the best candidate.")

        if first_sig:
            res_prefix = Path(image_path).stem + "_"

            # Để sử dụng lại hàm save_results mà không làm thay đổi cấu trúc,
            # ta tạo một bản copy kết quả chỉ chứa duy nhất signature này.
            single_result = results.copy()
            single_result["signatures"] = [first_sig]

            save_results(single_result, output_dir,
                         result_prefix=res_prefix, debug_prefix="")
            return first_sig["image"]

        return None
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        raise


if __name__ == "__main__":
    # IMAGE = "20260512092030408_0001.jpg"
    IMAGE = "20260512092310441_0011.jpg"

    # process_image_get_all_result(
    #     IMAGE,
    #     output_dir="output"
    # )

    process_image_get_one_result(
        IMAGE,
        output_dir="output"
    )
