"""Cấu hình tên mô hình và các tập nhãn dùng chung cho MyTravelHelper."""

# 1. Hai mô hình đa ngôn ngữ
ZERO_SHOT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
NER_MODEL = "Davlan/distilbert-base-multilingual-cased-ner-hrl"

# 2. Nhãn cảm xúc tổng thể
SENTIMENT_LABELS = ["tích cực", "tiêu cực", "trung lập"]
SENTIMENT_HYPOTHESIS_TEMPLATE = "Cảm xúc của bài đánh giá này là {}."

# 3. Các khía cạnh cho Aspect-based Sentiment Analysis
ASPECTS = {
    "Price": "giá cả",
    "Service": "dịch vụ",
    "Rooms": "phòng ốc",
    "Food": "đồ ăn",
}
ASPECT_HYPOTHESIS_TEMPLATE = "Bài đánh giá này {}."

# 4. Các chủ đề cho Topic Detection
TOPICS = [
    "food",
    "accommodation",
    "price",
    "transportation",
    "service",
    "attractions",
    "cleanliness",
]

# 5. Các ý định (Intent) cho yêu cầu người dùng
INTENTS = [
    "tìm khách sạn hoặc chỗ ở",
    "đặt tour du lịch",
    "hỏi đường đi",
    "tìm quán ăn hoặc nhà hàng",
    "nhu cầu khác",
]
INTENT_HYPOTHESIS_TEMPLATE = "Người dùng đang muốn {}."

# 6. Ngưỡng tin cậy để lọc kết quả
TOPIC_THRESHOLD = 0.50