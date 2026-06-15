from pathlib import Path
import numpy as np
import cv2

from detector import TableDetector
from grid import GridDetector
from extractor import SignatureExtractor
import config
from config import (TOP_CUT_RATIO, BOTTOM_CUT_RATIO,
                    LEFT_CUT_RATIO, RIGHT_CUT_RATIO)

import os


def get_long_path(path):
    """
    Hỗ trợ đường dẫn siêu dài (>260 ký tự) trên Windows.
    """
    if os.name == 'nt':
        abs_path = os.path.abspath(path)
        if not abs_path.startswith('\\\\?\\'):
            return '\\\\?\\' + abs_path
    return path


def rectify_document(image, angle):
    """
    Xoay thẳng toàn bộ trang tài liệu dựa trên góc đã tính toán từ TableDetector.
    Đảm bảo bảng được đưa về dạng Landscape (nằm ngang) để các bước sau xử lý ổn định.
    """
    (h_orig, w_orig) = image.shape[:2]
    M_rot = cv2.getRotationMatrix2D((w_orig // 2, h_orig // 2), angle, 1.0)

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
    # Sử dụng numpy để đọc ảnh nhằm tránh lỗi giới hạn độ dài đường dẫn (MAX_PATH) trên Windows
    image_data = np.fromfile(get_long_path(image_path), dtype=np.uint8)
    image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image at {image_path}")

    detector = TableDetector()
    det_res = detector.detect(image)

    results = {
        "signatures": [],
        "debug_data": {
            "original_image": image,
            "table_image": det_res.get("table"),
            "detector_result": det_res,
            "grid_result": {},
            "cell_debugs": {}
        }
    }

    if det_res["table"] is None:
        results["error"] = "Không tìm thấy bảng chữ ký hợp lệ. Vui lòng kiểm tra lại độ sáng hoặc căn lề của ảnh quét."
        return results

    table = det_res["table"]
    grid = GridDetector()
    grid_res = grid.detect(table)
    results["debug_data"]["grid_result"] = grid_res

    extractor = SignatureExtractor()

    # Lấy thông tin ngữ cảnh để crop signature với padding thực thụ
    rotated_page = det_res.get("rotated", table)
    off_x, off_y = det_res.get("table_offset", (0, 0))

    for cell in grid_res["cells"]:
        idx = cell["id"]
        x, y, w, h = cell["bbox"]

        # Tính toán vị trí tuyệt đối của ô trong trang đã xoay
        cell_bbox_in_page = (x + off_x, y + off_y, w, h)

        # Thực hiện trích xuất dựa trên ngữ cảnh trang giấy để PADDING có hiệu lực
        ext_res = extractor.extract(
            rotated_page,
            cell_id=idx,
            cell_bbox=cell_bbox_in_page
        )

        results["signatures"].append({
            "id": idx,
            "image": ext_res["signature"],
            "bbox": ext_res["bbox"],
            "cell_bbox": cell["bbox"]
        })

        if config.DEBUG_MODE:
            results["debug_data"]["cell_debugs"][idx] = ext_res["debug_components"]

    return results


def save_results(results, output_path, result_prefix="", debug_prefix="", source_path=None):
    """
    Hàm thực hiện I/O: Lưu ảnh kết quả và ảnh debug.
    """
    long_out = get_long_path(output_path)
    os.makedirs(long_out, exist_ok=True)

    debug_data = results["debug_data"]
    image = debug_data["original_image"]
    table = debug_data["table_image"]
    det_res = debug_data["detector_result"]
    grid_res = debug_data["grid_result"]

    # 0. Lưu ảnh gốc input với tên giữ nguyên nếu được cung cấp
    if source_path:
        src = get_long_path(source_path)
        dst = get_long_path(os.path.join(output_path, Path(source_path).name))
        # Copy trực tiếp byte nhị phân để giữ nguyên MD5
        with open(src, 'rb') as f_src, open(dst, 'wb') as f_dst:
            f_dst.write(f_src.read())

    # Xác định định dạng ảnh đầu ra dựa trên file gốc (mặc định là .png nếu không xác định được)
    output_ext = ".png"
    if source_path:
        file_ext = Path(source_path).suffix.lower()
        # Kiểm tra xem định dạng có nằm trong danh sách hỗ trợ của OpenCV không
        if file_ext in {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff'}:
            output_ext = file_ext

    # 1. Lưu các chữ ký trích xuất được với định dạng tương ứng
    for item in results["signatures"]:
        if item["image"] is not None:
            filename = f"{result_prefix}result_signature_{item['id']}{output_ext}"
            save_path = get_long_path(os.path.join(output_path, filename))
            _, buffer = cv2.imencode(output_ext, item["image"])
            buffer.tofile(save_path)

    # 2. Xử lý ảnh Debug nếu chế độ DEBUG_MODE bật
    if config.DEBUG_MODE:
        # --- Step 0: Preprocessing & Line Extraction Masks (Table Detection) ---
        if "gray_pre" in det_res:
            filename = f"{debug_prefix}debug_step0_1_detector_clahe.jpg"
            save_path = get_long_path(os.path.join(output_path, filename))
            _, buffer = cv2.imencode(".jpg", det_res["gray_pre"])
            buffer.tofile(save_path)

        if "binary" in det_res:
            filename = f"{debug_prefix}debug_step0_2_detector_binary.jpg"
            save_path = get_long_path(os.path.join(output_path, filename))
            _, buffer = cv2.imencode(".jpg", det_res["binary"])
            buffer.tofile(save_path)

        if "horizontal" in det_res:
            filename = f"{debug_prefix}debug_step1_1_detector_mask_h.jpg"
            save_path = get_long_path(os.path.join(output_path, filename))
            _, buffer = cv2.imencode(".jpg", det_res["horizontal"])
            buffer.tofile(save_path)

        if "vertical" in det_res:
            filename = f"{debug_prefix}debug_step1_2_detector_mask_v.jpg"
            save_path = get_long_path(os.path.join(output_path, filename))
            _, buffer = cv2.imencode(".jpg", det_res["vertical"])
            buffer.tofile(save_path)

        if "mask" in det_res:
            filename = f"{debug_prefix}debug_step1_3_detector_mask_table.jpg"
            save_path = get_long_path(os.path.join(output_path, filename))
            _, buffer = cv2.imencode(".jpg", det_res["mask"])
            buffer.tofile(save_path)

        if "binary" in grid_res:
            filename = f"{debug_prefix}debug_step3_1_grid_binary.jpg"
            save_path = get_long_path(os.path.join(output_path, filename))
            _, buffer = cv2.imencode(".jpg", grid_res["binary"])
            buffer.tofile(save_path)

        # --- Step 1: Phát hiện bảng trên ảnh gốc ---
        if det_res.get("contour") is not None:
            debug_orig = image.copy()
            box = det_res.get(
                "deskew_box", det_res["contour"]).astype(np.int32)
            # Chuẩn hóa về dạng (N, 2) để truy cập tọa độ an toàn cho cả contour và boxPoints
            points_simple = box.reshape(-1, 2)
            txt_x, txt_y = points_simple[0]

            cv2.drawContours(debug_orig, [box], 0, (0, 0, 255), 8)
            cv2.putText(debug_orig, "STEP 1: Table Detection", (int(txt_x), int(max(50, txt_y - 20))),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)

            filename = f"{debug_prefix}debug_step1_4_table_detection.jpg"
            save_path = get_long_path(os.path.join(output_path, filename))
            _, buffer = cv2.imencode(".jpg", debug_orig)
            buffer.tofile(save_path)

        # --- Step 1_5: Vẽ các góc (Points) thực tế dùng để cắt bảng ---
        if det_res.get("points") is not None:
            debug_pts = image.copy()
            pts = det_res["points"].astype(np.int32)
            # Vẽ các điểm góc (xanh lá) và đánh số (đỏ) để kiểm tra thứ tự
            for i, p in enumerate(pts):
                cv2.circle(debug_pts, tuple(p), 15, (0, 255, 0), -1)
                cv2.putText(debug_pts, str(i), (p[0] + 15, p[1] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)

            filename = f"{debug_prefix}debug_step1_5_table_corners.jpg"
            save_path = get_long_path(os.path.join(output_path, filename))
            _, buffer = cv2.imencode(".jpg", debug_pts)
            buffer.tofile(save_path)

        # --- Step 2: Xoay thẳng trang tài liệu (Deskew/Rectify) ---
        if det_res.get("contour") is not None:
            rectified, M_rot = rectify_document(image, det_res.get("angle", 0))
            # Vẽ lưới tham chiếu mỏng để kiểm tra độ thẳng
            h_r, w_r = rectified.shape[:2]
            for y_coord in range(0, h_r, 100):
                cv2.line(rectified, (0, y_coord),
                         (w_r, y_coord), (210, 210, 210), 1)

            # Ánh xạ vùng bảng sang tọa độ mới để vẽ minh họa
            if det_res.get("points") is not None:
                pts = det_res["points"].reshape(-1, 1, 2).astype(np.float32)
                transformed_pts = cv2.transform(pts, M_rot)
                cv2.drawContours(
                    rectified, [transformed_pts.astype(np.int32)], -1, (0, 0, 255), 4)

            cv2.putText(rectified, "STEP 2: Rectified Page", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)

            filename = f"{debug_prefix}debug_step2_1_page_rectification.jpg"
            save_path = get_long_path(os.path.join(output_path, filename))
            _, buffer = cv2.imencode(".jpg", rectified)
            buffer.tofile(save_path)

        # --- Step 2_2: Ảnh bảng sau khi cắt (Crop) và xoay thẳng (Deskew/Perspective) ---
        if table is not None:
            filename = f"{debug_prefix}debug_step2_2_table_extracted.jpg"
            save_path = get_long_path(os.path.join(output_path, filename))
            # Vẽ thêm text để biết phương pháp đã dùng
            method_txt = det_res.get("method", "unknown")
            debug_table_raw = table.copy()
            cv2.putText(debug_table_raw, f"Method: {method_txt}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            _, buffer = cv2.imencode(".jpg", debug_table_raw)
            buffer.tofile(save_path)

        # --- Step 3: Phân tích lưới (Grid) trên bảng đã cắt ---
        if table is not None:
            debug_table = table.copy()
            cv2.putText(debug_table, "STEP 3: Grid & Result detection", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)

        # Lưu thêm mask của Grid (trên ảnh đã crop/deskew)
        if "horizontal" in grid_res:
            filename = f"{debug_prefix}debug_step3_2_grid_mask_h.jpg"
            save_path = get_long_path(os.path.join(output_path, filename))
            _, buffer = cv2.imencode(".jpg", grid_res["horizontal"])
            buffer.tofile(save_path)

        if "vertical" in grid_res:
            filename = f"{debug_prefix}debug_step3_3_grid_mask_v.jpg"
            save_path = get_long_path(os.path.join(output_path, filename))
            _, buffer = cv2.imencode(".jpg", grid_res["vertical"])
            buffer.tofile(save_path)

            for item in results["signatures"]:
                x, y, w, h = item["cell_bbox"]
                # Màu xanh lá (Green) cho Grid
                cv2.rectangle(debug_table, (x, y),
                              (x + w, y + h), (0, 255, 0), 3)
                cv2.putText(debug_table, f"Cell {item['id']}", (x + 10, y + 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 180, 0), 2)

                if item["bbox"] is not None:
                    sx, sy, sw, sh = item["bbox"]
                    # Màu xanh dương (Blue) cho Signature Box như yêu cầu
                    cv2.rectangle(debug_table, (x + sx, y + sy),
                                  (x + sx + sw, y + sy + sh), (255, 0, 0), 5)
            filename = f"{debug_prefix}debug_step3_4_grid_summary.jpg"
            save_path = get_long_path(os.path.join(output_path, filename))
            _, buffer = cv2.imencode(".jpg", debug_table)
            buffer.tofile(save_path)

        # --- Step 4: Chi tiết trích xuất từng ô (Mask loại bỏ label) ---
        for idx, mask_img in debug_data["cell_debugs"].items():
            if mask_img is not None:
                filename = f"{debug_prefix}debug_step4_1_cell_{idx}_extraction.jpg"
                save_path = get_long_path(os.path.join(output_path, filename))
                _, buffer = cv2.imencode(".jpg", mask_img)
                buffer.tofile(save_path)


def process_image_get_all_result(image_path, output_dir="output"):
    """
    Hàm wrapper duy trì interface cũ nhưng đã được refactor bên trong.
    """
    try:
        results = process_signature_extraction(image_path)

        # result_prefix lấy từ tên file gốc, debug_prefix để trống
        res_prefix = Path(image_path).stem + "_"

        save_results(results, output_dir,
                     result_prefix=res_prefix, debug_prefix=res_prefix, source_path=image_path)

        if "error" in results:
            raise RuntimeError(results["error"])
    except Exception as e:
        # Ngay cả khi lỗi (ví dụ: Không tìm thấy bảng), vẫn lưu ảnh gốc vào thư mục output để dễ theo dõi
        src_long = get_long_path(image_path)
        if os.path.exists(src_long):
            long_out = get_long_path(output_dir)
            os.makedirs(long_out, exist_ok=True)
            save_path = get_long_path(os.path.join(
                output_dir, Path(image_path).name))
            try:
                with open(src_long, 'rb') as f_src, open(save_path, 'wb') as f_dst:
                    f_dst.write(f_src.read())
            except:
                pass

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
        if config.DEBUG_MODE:
            print(
                f"\n--- Evaluating signature quality for: {Path(image_path).name} ---")

        def is_good_signature(sig):
            """Kiểm tra chữ ký có bị chạm mép dẫn đến thiếu nét không."""
            if sig["image"] is None or sig["bbox"] is None:
                if config.DEBUG_MODE:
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

            if config.DEBUG_MODE:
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
            if config.DEBUG_MODE:
                print(
                    "  -> No perfect signature found. Falling back to first available image.")
            first_sig = next(
                (s for s in results["signatures"] if s["image"] is not None), None)

        if first_sig and config.DEBUG_MODE:
            print(
                f"  -> Selected Cell {first_sig['id']} as the best candidate.")

        if first_sig:
            res_prefix = Path(image_path).stem + "_"

            # Để sử dụng lại hàm save_results mà không làm thay đổi cấu trúc,
            # ta tạo một bản copy kết quả chỉ chứa duy nhất signature này.
            single_result = results.copy()
            single_result["signatures"] = [first_sig]

            save_results(single_result, output_dir,
                         result_prefix=res_prefix, debug_prefix=res_prefix, source_path=image_path)

            if "error" in results:
                raise RuntimeError(results["error"])
            return first_sig["image"]

        if "error" in results:
            raise RuntimeError(results["error"])
        return None
    except Exception as e:
        # Ngay cả khi lỗi, vẫn lưu ảnh gốc vào thư mục output
        src_long = get_long_path(image_path)
        if os.path.exists(src_long):
            long_out = get_long_path(output_dir)
            os.makedirs(long_out, exist_ok=True)
            save_path = get_long_path(os.path.join(
                output_dir, Path(image_path).name))
            try:
                with open(src_long, 'rb') as f_src, open(save_path, 'wb') as f_dst:
                    f_dst.write(f_src.read())
            except:
                pass

        print(f"Error processing {image_path}: {e}")
        raise
