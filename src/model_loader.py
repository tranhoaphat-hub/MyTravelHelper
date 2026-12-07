"""Nạp và cache các Hugging Face pipeline cho Streamlit và Notebook."""

import streamlit as st
from transformers import pipeline


def create_zero_shot_pipeline(model_name: str):
    """Khởi tạo pipeline Zero-Shot (dùng cho Notebook test trực tiếp, không qua Streamlit cache)."""
    return pipeline("zero-shot-classification", model=model_name)


def create_ner_pipeline(model_name: str):
    """Khởi tạo pipeline NER (aggregation_strategy='simple' để gộp các mảnh từ thành thực thể hoàn chỉnh)."""
    return pipeline(
        "token-classification",
        model=model_name,
        aggregation_strategy="simple",
    )


@st.cache_resource(show_spinner="Đang tải mô hình Zero-Shot...")
def get_zero_shot_pipeline(model_name: str):
    """Cache mô hình Zero-Shot vào RAM (yêu cầu [N2]: chỉ load 1 lần trên Streamlit)."""
    return create_zero_shot_pipeline(model_name)


@st.cache_resource(show_spinner="Đang tải mô hình NER...")
def get_ner_pipeline(model_name: str):
    """Cache mô hình NER vào RAM (yêu cầu [N2]: chỉ load 1 lần trên Streamlit)."""
    return create_ner_pipeline(model_name)