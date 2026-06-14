"""
Các tham số của chương trình
"""

# =============================================================================
# 1. CẤU HÌNH DÙNG CHUNG
# =============================================================================

# Bật/Tắt chế độ debug để lưu các ảnh xử lý từng bước (Step 1-4)
# DEBUG_MODE = True
DEBUG_MODE = False


# =============================================================================
# 2. CẤU HÌNH DETECT BOX (Table & Grid Detection)
# =============================================================================

# Tham số cho TableDetector (Tìm cấu trúc bảng lớn)
# - Tăng: Nhạy hơn với các đường kẻ mờ, đứt đoạn (tốt cho ảnh chất lượng thấp).
# - Giảm: Khắt khe hơn, chỉ nhận các đường kẻ rõ nét (tránh bắt nhầm các khối văn bản).
DETECTOR_H_RATIO = 150
DETECTOR_V_RATIO = 150

# Ngưỡng độ bão hòa màu (Saturation) để lọc mực màu khi detect table (0-255)
# - Các nét mực đen/xám thường có Saturation thấp (< 50-70).
# - Các nét chữ ký xanh/đỏ thường có Saturation cao (> 100).
DETECTOR_SAT_THRESHOLD = 70

# Tham số nâng cao để xử lý bảng mờ và dòng chấm
# - Tỉ lệ chiều dài tối thiểu của một đoạn đường kẻ (so với chiều rộng/cao ảnh)
TABLE_MIN_LINE_LEN_RATIO = 0.01
# - Kích thước kernel để nối các đoạn đứt quãng (pixel)
TABLE_PROJECTION_RATIO = 0.25  # Tỉ lệ ngưỡng của projection để phát hiện đỉnh
# Chiều dài tối thiểu (pixel) của một "đỉnh" trong profile chiếu
TABLE_MIN_LINE_LENGTH = 5
TABLE_GAP_CLOSE_SIZE = 30  # Khoảng cách tối đa để nối liền các nét đứt
TABLE_CLOSE_KERNEL_SIZE = 5  # Kích thước kernel thực tế cho phép tuning độc lập

# Ngưỡng khoảng cách (pixel) để gom nhóm các đường kẻ gần nhau thành một
# - Tăng: Tránh hiện tượng lưới bị kép khi đường kẻ bảng quá dày.
# - Giảm: Giữ được các ô có kích thước rất hẹp mà không bị gộp nhầm.
GRID_CLUSTER_DISTANCE = 5
# Chiều dài tối thiểu (pixel) của một "đỉnh" trong profile chiếu để được coi là đường kẻ
GRID_MIN_LINE_LENGTH = 5
# Tỉ lệ ngưỡng của profile chiếu để phát hiện đỉnh (0.0 - 1.0)
# - Tăng: Chỉ lấy các đường kẻ đậm, rõ.
# - Giảm: Nhặt được cả các đường kẻ rất mờ.
GRID_PROJECTION_RATIO = 0.25

# Tỉ lệ cửa sổ tìm kiếm để "snap" đường kẻ thật vào vị trí lý thuyết (2 cột, 3 hàng)
# Ví dụ: 0.15 nghĩa là tìm trong khoảng +/- 15% kích thước bảng quanh vị trí 1/2, 1/3...
COLUMN_SEARCH_WINDOW_RATIO = 0.15
ROW_SEARCH_WINDOW_RATIO = 0.12


# =============================================================================
# 3. CẤU HÌNH DETECT SIGNATURE (Extraction & Merging)
# =============================================================================

# Giúp ảnh đầu ra không bị quá sát nét mực và trông tự nhiên hơn
# - Tăng: Ảnh kết quả có nhiều khoảng trắng xung quanh hơn.
# - Giảm: Ảnh bị cắt sát vào nét mực hơn.
PADDING = 20

# Ngưỡng diện tích tối thiểu (tính bằng pixel) để một thành phần liên thông được công nhận là chữ ký
# Các vùng có diện tích nhỏ hơn ngưỡng này sẽ bị coi là nhiễu và bị loại bỏ
# - Tăng: Loại bỏ nhiễu tốt hơn, nhưng dễ mất các nét chữ ký nhỏ hoặc mờ.
# - Giảm: Giữ được các nét mảnh, nhưng dễ bị dính các chấm nhiễu li ti.
MIN_SIGNATURE_AREA = 150

# Tham số cho SignatureExtractor (Xóa nhiễu đường kẻ trong ô nhỏ)
# Ratio lớn hơn (Kernel ngắn hơn) giúp bảo vệ các nét ký ngang/dọc của người dùng
# - Tăng: Bảo vệ nét chữ ký tốt hơn, nhưng có thể để lại "vết sẹo" của đường kẻ bảng.
# - Giảm: Xóa sạch đường kẻ bảng hơn, nhưng dễ làm đứt hoặc mất các nét chữ ký thẳng.
EXTRACTOR_H_RATIO = 1
EXTRACTOR_V_RATIO = 1

# Tỉ lệ chiều cao của vùng cắt bỏ từ phía trên của ô (ví dụ: để loại bỏ "Chữ ký lần thứ X")
# - Tăng: Loại bỏ nhãn (label) và nhiễu biên trên sạch hơn, nhưng dễ cắt mất phần trên của chữ ký.
# - Giảm: Giữ toàn vẹn chữ ký, nhưng dễ bị dính chữ in sẵn trong ô.
TOP_CUT_RATIO = 0.115
BOTTOM_CUT_RATIO = 0.02
LEFT_CUT_RATIO = 0.01
RIGHT_CUT_RATIO = 0.01

# Tỉ lệ khoảng cách để gộp các nét chữ ký rời rạc (tính theo chiều rộng của ô)
# Nếu chữ ký bị rời rạc quá xa, hãy tăng giá trị này (ví dụ: 0.35 hoặc 0.4)
# - Tăng: Dễ dàng gom các nét ký rời rạc thành một ảnh duy nhất.
# - Giảm: Chữ ký dễ bị tách thành nhiều file ảnh nhỏ nếu người ký nhấc bút quá xa.
SIGNATURE_MERGE_DISTANCE_RATIO = 0.35

# Trọng số cho khoảng cách trục X và Y khi gộp chữ ký
# X_WEIGHT nhỏ (ví dụ 0.5) giúp hệ thống ưu tiên gộp các nét theo chiều ngang hơn
SIGNATURE_MERGE_X_WEIGHT = 0.4
SIGNATURE_MERGE_Y_WEIGHT = 0.4
