"""
Các tham số của chương trình
"""

# Giúp ảnh đầu ra không bị quá sát nét mực và trông tự nhiên hơn
PADDING = 60

# Ngưỡng diện tích tối thiểu (tính bằng pixel) để một thành phần liên thông được công nhận là chữ ký
# Các vùng có diện tích nhỏ hơn ngưỡng này sẽ bị coi là nhiễu và bị loại bỏ
MIN_SIGNATURE_AREA = 100  # Tăng giá trị này để bỏ qua các chấm bụi nhỏ hơn

# Tham số cho TableDetector (Tìm cấu trúc bảng lớn)
DETECTOR_H_RATIO = 40
DETECTOR_V_RATIO = 40

# Tham số cho SignatureExtractor (Xóa nhiễu đường kẻ trong ô nhỏ)
# Ratio lớn hơn (Kernel ngắn hơn) giúp bảo vệ các nét ký ngang/dọc của người dùng
EXTRACTOR_H_RATIO = 1
EXTRACTOR_V_RATIO = 1

# Ngưỡng khoảng cách (pixel) để gom nhóm các đường kẻ gần nhau thành một
GRID_CLUSTER_DISTANCE = 15
# Chiều dài tối thiểu (pixel) của một "đỉnh" trong profile chiếu để được coi là đường kẻ
GRID_MIN_LINE_LENGTH = 8
# Tỉ lệ ngưỡng của profile chiếu để phát hiện đỉnh (0.0 - 1.0)
GRID_PROJECTION_RATIO = 0.25

# Tỉ lệ chiều rộng của cửa sổ tìm kiếm cho các đường cột (ví dụ: 0.15 = 15% chiều rộng ô)
COLUMN_SEARCH_WINDOW_RATIO = 0.15
# Tỉ lệ chiều cao của cửa sổ tìm kiếm cho các đường hàng (ví dụ: 0.12 = 12% chiều cao ô)
ROW_SEARCH_WINDOW_RATIO = 0.12

# Tỉ lệ chiều cao của vùng cắt bỏ từ phía trên của ô (ví dụ: để loại bỏ "Chữ ký lần thứ X")
TOP_CUT_RATIO = 0.15
# Tỉ lệ chiều cao của vùng cắt bỏ từ phía dưới của ô (ví dụ: để loại bỏ ghi chú chân trang)
BOTTOM_CUT_RATIO = 0.03
# Tỉ lệ chiều rộng của vùng cắt bỏ từ phía trái của ô (ví dụ: để loại bỏ đường viền)
LEFT_CUT_RATIO = 0.015
# Tỉ lệ chiều rộng của vùng cắt bỏ từ phía phải của ô (ví dụ: để loại bỏ đường viền)
RIGHT_CUT_RATIO = 0.015

# Tỉ lệ khoảng cách để gộp các nét chữ ký rời rạc (tính theo chiều rộng của ô)
# Nếu chữ ký bị rời rạc quá xa, hãy tăng giá trị này (ví dụ: 0.35 hoặc 0.4)
SIGNATURE_MERGE_DISTANCE_RATIO = 0.45

# Trọng số cho khoảng cách trục X và Y khi gộp chữ ký
# X_WEIGHT nhỏ (ví dụ 0.5) giúp hệ thống ưu tiên gộp các nét theo chiều ngang hơn
SIGNATURE_MERGE_X_WEIGHT = 0.4
SIGNATURE_MERGE_Y_WEIGHT = 1.0

# Bật/Tắt chế độ debug để lưu các ảnh xử lý từng bước (Step 1-4)
DEBUG_MODE = True
