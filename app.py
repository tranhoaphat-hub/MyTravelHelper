"""Giao diện Streamlit cho ứng dụng trợ lý du lịch MyTravelHelper."""

import streamlit as st

from src.config import NER_MODEL, ZERO_SHOT_MODEL
from src.model_loader import get_ner_pipeline, get_zero_shot_pipeline
from src.nlp_services import (
    analyze_aspects,
    analyze_sentiment,
    analyze_user_request,
    detect_topics,
)

SENTIMENT_VI = {
    "tích cực": "Tích cực",
    "tiêu cực": "Tiêu cực",
    "trung lập": "Trung lập",
}

ASPECT_VI = {
    "Price": "Giá cả",
    "Service": "Dịch vụ",
    "Rooms": "Phòng ốc",
    "Food": "Đồ ăn",
}

ASPECT_STATUS_VI = {
    "Positive": "Khen / Hài lòng",
    "Negative": "Chê / Chưa ổn",
    "Not mentioned": "Không nhắc tới",
}

TOPIC_VI = {
    "food": "Đồ ăn",
    "accommodation": "Chỗ ở",
    "price": "Giá cả",
    "transportation": "Di chuyển",
    "service": "Dịch vụ",
    "attractions": "Điểm tham quan",
    "cleanliness": "Vệ sinh / Sạch sẽ",
}

INTENT_VI = {
    "tìm khách sạn hoặc chỗ ở": "Tìm khách sạn / chỗ ở",
    "đặt tour du lịch": "Đặt tour du lịch",
    "hỏi đường đi": "Hỏi đường đi",
    "tìm quán ăn hoặc nhà hàng": "Tìm quán ăn / nhà hàng",
    "nhu cầu khác": "Nhu cầu khác",
}

ENTITY_VI = {
    "LOC": "Địa điểm",
    "ORG": "Tổ chức / Địa danh",
    "PER": "Tên người",
    "MISC": "Thông tin khác",
    "TIME": "Thời gian",
}

st.set_page_config(
    page_title="MyTravelHelper",
    page_icon="✈️",
    layout="wide",
)

st.title("MyTravelHelper")
st.caption("Đọc nhanh review chuyến đi & hiểu yêu cầu du lịch của bạn")

with st.sidebar:
    st.subheader("Mô hình đang chạy")
    st.write(f"**Hiểu ngữ nghĩa:** `{ZERO_SHOT_MODEL}`")
    st.write(f"**Nhận diện từ khóa:** `{NER_MODEL}`")
    st.divider()
    st.markdown(
        "**Mấy câu mẫu để bạn thử nhanh:**\n"
        "- *Review:* Phòng sạch sẽ, nhân viên nhiệt tình nhưng đồ ăn sáng hơi ít và giá hơi cao.\n"
        "- *Yêu cầu:* Tìm giúp tôi khách sạn ở Đà Nẵng vào ngày mai."
    )

tab_review, tab_request = st.tabs(
    ["Đọc Review Chuyến Đi", "Hỏi / Tìm Chuyến Đi"]
)

with tab_review:
    st.subheader("Xem nhanh cảm xúc và các điểm được khen/chê")
    review_text = st.text_area(
        "Dán đoạn review của khách vào đây:",
        value="Phòng sạch sẽ, nhân viên nhiệt tình nhưng đồ ăn sáng hơi ít và giá hơi cao.",
        height=120,
    )

    if st.button("Phân tích review", type="primary"):
        if not review_text.strip():
            st.warning("Bạn chưa nhập review nào nè, gõ thử vài dòng rồi bấm lại nhé!")
        else:
            classifier = get_zero_shot_pipeline(ZERO_SHOT_MODEL)
            with st.spinner("Đang đọc lướt review..."):
                sentiment_res = analyze_sentiment(review_text, classifier)
                aspect_res = analyze_aspects(review_text, classifier)
                topic_res = detect_topics(review_text, classifier)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Cảm nhận chung")
                top_label = sentiment_res["top_label"]
                st.metric(
                    label="Đánh giá tổng thể",
                    value=SENTIMENT_VI.get(top_label, top_label),
                    delta=f"Độ chắc chắn: {sentiment_res['top_score']:.1%}",
                )
                st.dataframe(
                    [
                        {
                            "Mức độ": SENTIMENT_VI.get(k, k),
                            "Tỷ lệ": f"{v:.1%}",
                        }
                        for k, v in sentiment_res["scores"].items()
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

            with col2:
                st.markdown("#### Review này nhắc tới chuyện gì?")
                if topic_res["detected"]:
                    st.dataframe(
                        [
                            {
                                "Chủ đề": TOPIC_VI.get(item["topic"], item["topic"]),
                                "Độ liên quan": f"{item['score']:.1%}",
                            }
                            for item in topic_res["detected"]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Chưa thấy chủ đề nào nổi bật hẳn trong đoạn này.")

                with st.expander("Xem điểm của tất cả chủ đề"):
                    st.dataframe(
                        [
                            {
                                "Chủ đề": TOPIC_VI.get(k, k),
                                "Tỷ lệ": f"{v:.1%}",
                            }
                            for k, v in topic_res["all_scores"].items()
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )

            st.markdown("#### Chi tiết từng khía cạnh")
            st.dataframe(
                [
                    {
                        "Khía cạnh": ASPECT_VI.get(item["aspect"], item["aspect"]),
                        "Nhận xét": ASPECT_STATUS_VI.get(
                            item["sentiment"], item["sentiment"]
                        ),
                        "Độ chắc chắn": f"{item['confidence']:.1%}",
                    }
                    for item in aspect_res
                ],
                use_container_width=True,
                hide_index=True,
            )

with tab_request:
    st.subheader("Hiểu nhu cầu và nhặt thông tin chính từ câu hỏi")
    request_text = st.text_input(
        "Bạn đang cần tìm hoặc hỏi gì cho chuyến đi?",
        value="Tìm giúp tôi khách sạn ở Đà Nẵng vào ngày mai.",
    )

    if st.button("Xem gợi ý hiểu câu", type="primary"):
        if not request_text.strip():
            st.warning("Bạn nhập câu hỏi trước đã nha!")
        else:
            zero_shot_cls = get_zero_shot_pipeline(ZERO_SHOT_MODEL)
            ner_cls = get_ner_pipeline(NER_MODEL)
            with st.spinner("Đang đọc câu yêu cầu..."):
                req_res = analyze_user_request(request_text, zero_shot_cls, ner_cls)

            col_intent, col_entity = st.columns(2)
            with col_intent:
                st.markdown("#### Bạn đang muốn...")
                top_intent = req_res["top_intent"]
                st.metric(
                    label="Nhu cầu chính",
                    value=INTENT_VI.get(top_intent, top_intent),
                    delta=f"Độ chắc chắn: {req_res['top_score']:.1%}",
                )
                with st.expander("Xem các khả năng khác"):
                    st.dataframe(
                        [
                            {
                                "Nhu cầu": INTENT_VI.get(k, k),
                                "Tỷ lệ": f"{v:.1%}",
                            }
                            for k, v in req_res["intent_scores"].items()
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )

            with col_entity:
                st.markdown("#### Thông tin chính nhặt được")
                if req_res["entities"]:
                    st.dataframe(
                        [
                            {
                                "Thông tin": ENTITY_VI.get(ent["entity"], ent["entity"]),
                                "Nội dung": ent["text"],
                                "Độ chắc chắn": f"{ent['score']:.1%}",
                            }
                            for ent in req_res["entities"]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Chưa thấy địa điểm hay mốc thời gian cụ thể nào trong câu này.")
