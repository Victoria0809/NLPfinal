import streamlit as st
import streamlit.components.v1 as components
import os

st.set_page_config(
    page_title="NLP 随堂Vibe Coding成果展示",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")

if os.path.exists(html_path):
    with open(html_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    components.html(html_content, height=900, scrolling=True)
else:
    st.error(f"未找到前端文件: {html_path}")
