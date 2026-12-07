"""Các dịch vụ xử lý ngôn ngữ tự nhiên cho ứng dụng MyTravelHelper."""

import re
from typing import Any, Dict, List

from src.config import (
    ASPECT_HYPOTHESIS_TEMPLATE,
    ASPECTS,
    INTENT_HYPOTHESIS_TEMPLATE,
    INTENTS,
    SENTIMENT_HYPOTHESIS_TEMPLATE,
    SENTIMENT_LABELS,
    TOPIC_THRESHOLD,
    TOPICS,
)

TIME_PATTERN = re.compile(
    r"\b("
    r"today|tomorrow|tonight|this weekend|next week|next month|"
    r"hôm nay|ngày mai|ngày mốt|tối nay|cuối tuần|tuần sau|tháng sau|"
    r"\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?"
    r")\b",
    flags=re.IGNORECASE,
)


def analyze_sentiment(text: str, classifier: Any) -> Dict[str, Any]:
    """Phân tích cảm xúc tổng thể (tích cực, tiêu cực, trung lập) của một đánh giá."""
    result = classifier(
        text,
        candidate_labels=SENTIMENT_LABELS,
        hypothesis_template=SENTIMENT_HYPOTHESIS_TEMPLATE,
        multi_label=False,
    )
    scores = {
        label: round(float(score), 4)
        for label, score in zip(result["labels"], result["scores"])
    }
    return {
        "top_label": result["labels"][0],
        "top_score": round(float(result["scores"][0]), 4),
        "scores": scores,
    }


def analyze_aspects(
    text: str,
    classifier: Any,
    aspects: Dict[str, str] = ASPECTS,
) -> List[Dict[str, Any]]:
    """Phân tích cảm xúc theo từng khía cạnh du lịch (giá cả, dịch vụ, phòng ốc, đồ ăn)."""
    aspect_results = []
    for aspect_key, aspect_vi in aspects.items():
        positive_label = f"hài lòng hoặc khen về {aspect_vi}"
        negative_label = f"không hài lòng hoặc chê về {aspect_vi}"
        neutral_label = f"không nhắc tới {aspect_vi}"
        candidates = [positive_label, negative_label, neutral_label]

        result = classifier(
            text,
            candidate_labels=candidates,
            hypothesis_template=ASPECT_HYPOTHESIS_TEMPLATE,
            multi_label=False,
        )
        best_label = result["labels"][0]
        best_score = round(float(result["scores"][0]), 4)

        if best_label == positive_label:
            sentiment = "Positive"
        elif best_label == negative_label:
            sentiment = "Negative"
        else:
            sentiment = "Not mentioned"

        aspect_results.append(
            {
                "aspect": aspect_key,
                "sentiment": sentiment,
                "confidence": best_score,
            }
        )
    return aspect_results


def detect_topics(
    text: str,
    classifier: Any,
    topics: List[str] = TOPICS,
    threshold: float = TOPIC_THRESHOLD,
) -> Dict[str, Any]:
    """Nhận diện các chủ đề được nhắc đến trong bài đánh giá (đa nhãn)."""
    result = classifier(text, candidate_labels=topics, multi_label=True)
    all_scores = {
        label: round(float(score), 4)
        for label, score in zip(result["labels"], result["scores"])
    }
    detected = [
        {"topic": label, "score": score}
        for label, score in all_scores.items()
        if score >= threshold
    ]
    return {
        "detected": detected,
        "all_scores": all_scores,
    }


def analyze_user_request(
    text: str,
    zero_shot_classifier: Any,
    ner_pipeline: Any,
    intents: List[str] = INTENTS,
) -> Dict[str, Any]:
    """Phân loại ý định (intent) và trích xuất thực thể (entities) từ yêu cầu người dùng."""
    intent_res = zero_shot_classifier(
        text,
        candidate_labels=intents,
        hypothesis_template=INTENT_HYPOTHESIS_TEMPLATE,
        multi_label=False,
    )
    intent_scores = {
        label: round(float(score), 4)
        for label, score in zip(intent_res["labels"], intent_res["scores"])
    }

    raw_entities = ner_pipeline(text)
    entities = [
        {
            "entity": ent["entity_group"],
            "text": ent["word"].strip(),
            "score": round(float(ent["score"]), 4),
        }
        for ent in raw_entities
    ]

    for match in TIME_PATTERN.finditer(text):
        entities.append(
            {
                "entity": "TIME",
                "text": match.group(0),
                "score": 1.0,
            }
        )

    return {
        "top_intent": intent_res["labels"][0],
        "top_score": round(float(intent_res["scores"][0]), 4),
        "intent_scores": intent_scores,
        "entities": entities,
    }