from process_image import process_image_get_all_result, process_image_get_one_result
import config
import os
from pathlib import Path
import time


def get_long_path(path):
    """
    Hỗ trợ đường dẫn siêu dài cho Windows.
    """
    if os.name == 'nt':
        abs_path = os.path.abspath(path)
        if not abs_path.startswith('\\\\?\\'):
            return '\\\\?\\' + abs_path
    return path


def main():
    # Nhận đường dẫn (có thể là file đơn lẻ hoặc cả một thư mục)
    input_path = input(
        "Nhập đường dẫn file ảnh hoặc thư mục (hoặc kéo thả vào đây): ").strip('"')

    if not input_path or not os.path.exists(input_path):
        print("Đường dẫn không tồn tại!")
        return

    # 1. Hỏi về chế độ Debug
    debug_choice = input(
        "Bật chế độ Debug? (y/n, mặc định n): ").strip().lower()
    config.DEBUG_MODE = True if debug_choice == 'y' else False

    # 2. Hỏi về chế độ trích xuất
    mode_choice = input(
        "Trích xuất 1 hay tất cả? (1/all, mặc định 1): ").strip().lower()

    # 3. Hỏi về thư mục đầu ra
    base_output = input(
        "Nhập đường dẫn thư mục lưu kết quả (mặc định là vị trí đặt chương trình): ").strip() or "output"

    # Cải tiến: Tự động phân loại thư mục đầu ra dựa trên chế độ đã chọn
    if config.DEBUG_MODE:
        target_subdir = "debug_all" if mode_choice == "all" else "debug_one"
    elif mode_choice == "all":
        target_subdir = "all"
    else:
        target_subdir = "one"

    final_output_root = os.path.join(base_output, target_subdir)
    IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff'}

    # 1. Thu thập danh sách các file ảnh cần xử lý để đếm tổng số
    tasks = []
    if os.path.isfile(input_path):
        if Path(input_path).suffix.lower() in IMG_EXTS:
            tasks.append((input_path, final_output_root))
    else:
        print(f"Đang quét thư mục: {input_path}...")
        for root, dirs, files in os.walk(input_path):
            for file in files:
                if Path(file).suffix.lower() in IMG_EXTS:
                    rel_dir = os.path.relpath(root, input_path)
                    target_dir = os.path.join(final_output_root, rel_dir)
                    tasks.append((os.path.join(root, file), target_dir))

    total_files = len(tasks)
    if total_files == 0:
        print("Không tìm thấy file ảnh hợp lệ để xử lý.")
        input("\nNhấn Enter để thoát...")
        return

    print(f"Tìm thấy {total_files} file. Bắt đầu xử lý...")

    # 2. Xử lý và tính toán tiến độ, thời gian còn lại (ETA)
    processed_count = 0
    actual_run_count = 0
    total_run_time = 0

    for f_path, out_dir in tasks:
        processed_count += 1
        f_name = Path(f_path).name
        percent = (processed_count / total_files) * 100

        # Kiểm tra nếu đã có kết quả thì bỏ qua
        check_path = get_long_path(os.path.join(out_dir, f_name))
        if os.path.exists(check_path):
            print(
                f"[{processed_count}/{total_files}] {percent:.1f}% [BỎ QUA] {f_name}")
            continue

        print(f"[{processed_count}/{total_files}] {percent:.1f}% -> Đang xử lý: {f_name}...",
              end=" ", flush=True)
        start_tick = time.time()

        try:
            if mode_choice == "all":
                process_image_get_all_result(f_path, output_dir=out_dir)
            else:
                process_image_get_one_result(f_path, output_dir=out_dir)

            elapsed = time.time() - start_tick
            total_run_time += elapsed
            actual_run_count += 1

            # Tính toán thời gian trung bình của những ảnh THỰC TẾ được xử lý
            avg_time = total_run_time / actual_run_count
            remaining_count = total_files - processed_count
            eta_seconds = avg_time * remaining_count

            mins, secs = divmod(int(eta_seconds), 60)
            print(
                f"Xong ({elapsed:.1f}s) | Ước lượng thời gian còn lại: {mins}m{secs}s")

        except Exception as e:
            print(f"\n   [LỖI] {f_name}: {e}")

    print(
        f"\n[Thành công] Hoàn tất! Toàn bộ kết quả lưu tại: {os.path.abspath(final_output_root)}")

    input("\nXử lý hoàn tất. Nhấn Enter để thoát...")


if __name__ == "__main__":
    main()
