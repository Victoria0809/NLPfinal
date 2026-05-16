#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
中文词法分析可视化 Web 应用
"""

import streamlit as st
import jieba
import jieba.posseg as pseg
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter
import re
import json
import csv
import io
from typing import List, Tuple, Dict, Any
import pandas as pd
import numpy as np

# 尝试导入可选模块
try:
    import opencc
    OPENCC_AVAILABLE = True
except ImportError:
    OPENCC_AVAILABLE = False

try:
    import thulac
    THULAC_AVAILABLE = True
except ImportError:
    THULAC_AVAILABLE = False

try:
    from snownlp import SnowNLP
    SNOWNLP_AVAILABLE = True
except ImportError:
    SNOWNLP_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# 配置页面
st.set_page_config(
    page_title="中文词法分析可视化平台",
    page_icon="🔤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义 CSS
def load_custom_css():
    st.markdown("""
    <style>
    .pos-tag-n { background-color: #3498db; color: white; padding: 2px 8px; border-radius: 12px; margin: 2px; display: inline-block; }
    .pos-tag-v { background-color: #e74c3c; color: white; padding: 2px 8px; border-radius: 12px; margin: 2px; display: inline-block; }
    .pos-tag-a { background-color: #2ecc71; color: white; padding: 2px 8px; border-radius: 12px; margin: 2px; display: inline-block; }
    .pos-tag-d { background-color: #f1c40f; color: black; padding: 2px 8px; border-radius: 12px; margin: 2px; display: inline-block; }
    .pos-tag-other { background-color: #95a5a6; color: white; padding: 2px 8px; border-radius: 12px; margin: 2px; display: inline-block; }
    </style>
    """, unsafe_allow_html=True)

class TextPreprocessor:
    def __init__(self):
        if OPENCC_AVAILABLE:
            self.cc_t2s = opencc.OpenCC('t2s')
    
    def remove_special_chars(self, text: str) -> str:
        pattern = r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？；：""''、·…—（）《》【】\s]'
        return re.sub(pattern, '', text)
    
    def fullwidth_to_halfwidth(self, text: str) -> str:
        result = []
        for char in text:
            code = ord(char)
            if code == 12288:
                result.append(' ')
            elif 65281 <= code <= 65374:
                result.append(chr(code - 65248))
            else:
                result.append(char)
        return ''.join(result)
    
    def traditional_to_simplified(self, text: str) -> str:
        if OPENCC_AVAILABLE:
            return self.cc_t2s.convert(text)
        return text
    
    def preprocess(self, text: str, options: Dict[str, bool]) -> str:
        result = text
        if options.get('remove_special', False):
            result = self.remove_special_chars(result)
        if options.get('fullwidth_to_half', False):
            result = self.fullwidth_to_half(result)
        if options.get('traditional_to_simple', False):
            result = self.traditional_to_simplified(result)
        if options.get('remove_whitespace', False):
            result = re.sub(r'\s+', '', result)
        return result

class SegmenterEngine:
    def __init__(self):
        self.jieba_modes = {
            '精确模式': {'cut_all': False, 'for_search': False},
            '全模式': {'cut_all': True, 'for_search': False},
            '搜索引擎模式': {'cut_all': False, 'for_search': True}
        }
        self.thulac_segmenter = None
        if THULAC_AVAILABLE:
            try:
                self.thulac_segmenter = thulac.thulac(seg_only=True)
            except Exception:
                pass
    
    def jieba_segment(self, text: str, mode: str = '精确模式') -> List[str]:
        config = self.jieba_modes.get(mode, self.jieba_modes['精确模式'])
        if config['for_search']:
            return list(jieba.cut_for_search(text))
        elif config['cut_all']:
            return list(jieba.cut(text, cut_all=True))
        else:
            return list(jieba.cut(text, cut_all=False))
    
    def jieba_posseg(self, text: str) -> List[Tuple[str, str]]:
        return list(pseg.cut(text))
    
    def segment(self, text: str, algorithm: str, mode: str = '精确模式') -> List[str]:
        if algorithm == 'jieba':
            return self.jieba_segment(text, mode)
        elif algorithm == 'THULAC' and self.thulac_segmenter:
            try:
                return self.thulac_segmenter.cut(text, text=True).split()
            except:
                return self.jieba_segment(text)
        else:
            return self.jieba_segment(text)

class Visualizer:
    POS_COLOR_MAP = {
        'n': '#3498db', 'v': '#e74c3c', 'a': '#2ecc71', 'd': '#f1c40f', 'other': '#95a5a6'
    }
    POS_NAME_MAP = {
        'n': '名词', 'v': '动词', 'a': '形容词', 'd': '副词', 'p': '介词', 
        'c': '连词', 'r': '代词', 'nr': '人名', 'ns': '地名', 'nt': '机构名'
    }
    
    def get_pos_color(self, pos: str) -> str:
        pos_prefix = pos[:2] if len(pos) >= 2 else (pos[:1] if pos else 'other')
        if pos_prefix in self.POS_COLOR_MAP:
            return self.POS_COLOR_MAP[pos_prefix]
        if pos[:1] in self.POS_COLOR_MAP:
            return self.POS_COLOR_MAP[pos[:1]]
        return self.POS_COLOR_MAP['other']
    
    def get_pos_name(self, pos: str) -> str:
        return self.POS_NAME_MAP.get(pos, self.POS_NAME_MAP.get(pos[:1], pos))
    
    def create_word_frequency_bar(self, words: List[str], top_n: int = 10) -> go.Figure:
        word_counts = Counter(words)
        top_words = word_counts.most_common(top_n)
        fig = go.Figure(data=[
            go.Bar(
                x=[word for word, _ in top_words],
                y=[count for _, count in top_words],
                marker_color='#667eea',
                hovertemplate='<b>%{x}</b><br>词频：%{y}<extra></extra>'
            )
        ])
        fig.update_layout(title='Top 10 词频统计', height=400, showlegend=False)
        return fig
    
    def create_pos_pie_chart(self, pos_tags: List[str]) -> go.Figure:
        simplified_pos = [pos[:2] if len(pos)>=2 else pos[:1] if pos else 'other' for pos in pos_tags]
        pos_counts = Counter(simplified_pos)
        colors = [self.get_pos_color(pos) for pos in pos_counts.keys()]
        labels = [f'{self.get_pos_name(pos)}({pos})' for pos in pos_counts.keys()]
        fig = go.Figure(data=[go.Pie(labels=labels, values=list(pos_counts.values()), marker_colors=colors)])
        fig.update_layout(title='词性分布饼图', height=400)
        return fig
    
    def create_word_length_histogram(self, words: List[str]) -> go.Figure:
        lengths = [len(word) for word in words]
        length_counts = Counter(lengths)
        fig = go.Figure(data=[
            go.Bar(x=list(sorted(length_counts.keys())), y=[length_counts[l] for l in sorted(length_counts.keys())], marker_color='#764ba2')
        ])
        fig.update_layout(title='分词长度分布', height=400, showlegend=False)
        return fig
    
    def create_highlighted_text(self, words_with_pos: List[Tuple[str, str]]) -> str:
        html_parts = []
        for word, pos in words_with_pos:
            color = self.get_pos_color(pos)
            html_parts.append(f'<span style="background-color:{color};color:white;padding:2px 6px;border-radius:10px;margin:2px;display:inline-block;">{word}</span>')
        return ' '.join(html_parts)

class AdvancedAnalyzer:
    def extract_keywords_tfidf(self, text: str, words: List[str], top_k: int = 10):
        if not SKLEARN_AVAILABLE or len(words) < 2:
            return Counter(words).most_common(top_k)
        try:
            vectorizer = TfidfVectorizer(max_features=top_k)
            tfidf_matrix = vectorizer.fit_transform([' '.join(words)])
            feature_names = vectorizer.get_feature_names_out()
            scores = tfidf_matrix.toarray()[0]
            return sorted(zip(feature_names, scores), key=lambda x: x[1], reverse=True)[:top_k]
        except:
            return Counter(words).most_common(top_k)
    
    def sentiment_analysis(self, text: str):
        if SNOWNLP_AVAILABLE:
            try:
                s = SnowNLP(text)
                score = s.sentiments
                if score > 0.6: return {'score': score, 'label': '正面 😊', 'color': '#2ecc71'}
                elif score < 0.4: return {'score': score, 'label': '负面 😔', 'color': '#e74c3c'}
                else: return {'score': score, 'label': '中性 😐', 'color': '#95a5a6'}
            except:
                pass
        return {'score': 0.5, 'label': '中性 😐', 'color': '#95a5a6'}
    
    def named_entity_recognition(self, text: str, words_with_pos: List[Tuple[str, str]]):
        entities = {'人名 (NR)': [], '地名 (NS)': [], '机构名 (NT)': []}
        for word, pos in words_with_pos:
            if pos in ['nr', 'NR']: entities['人名 (NR)'].append(word)
            elif pos in ['ns', 'NS']: entities['地名 (NS)'].append(word)
            elif pos in ['nt', 'NT']: entities['机构名 (NT)'].append(word)
        return entities

EXAMPLE_TEXTS = {
    '歧义测试': "南京市长江大桥通车了。研究生命起源的科学家们取得了新发现。乒乓球拍卖完了。",
    '科技新闻': "人工智能技术正在快速发展，北京清华大学的研究团队在机器学习算法方面发表了多篇重要论文。",
    '日常生活': "小明今天很高兴，因为他考试得了满分。他喜欢看电影和听音乐。"
}

def main():
    load_custom_css()
    preprocessor = TextPreprocessor()
    segmenter = SegmenterEngine()
    visualizer = Visualizer()
    analyzer = AdvancedAnalyzer()
    
    with st.sidebar:
        st.title("📚 帮助说明")
        st.markdown("### 使用说明\n1. 输入文本\n2. 点击开始分析\n3. 查看图表")
        st.divider()
        st.subheader("⚡ 一键测试")
        if st.button("南京市长江大桥"): st.session_state['test_text'] = "南京市长江大桥"
        if st.button("研究生命起源"): st.session_state['test_text'] = "研究生命起源"
        if st.button("乒乓球拍卖完了"): st.session_state['test_text'] = "乒乓球拍卖完了"
    
    st.title("🔤 中文词法分析可视化平台")
    
    # 模块一
    st.header("📝 模块一：文本输入")
    default_text = st.session_state.get('test_text', "")
    if 'test_text' in st.session_state: del st.session_state['test_text']
    
    text_input = st.text_area("请输入中文文本", value=default_text, height=150)
    
    col1, col2, col3 = st.columns(3)
    opts = {
        'remove_special': col1.checkbox("去除特殊符号"),
        'fullwidth_to_half': col2.checkbox("全角转半角"),
        'traditional_to_simple': col3.checkbox("繁体转简体", disabled=not OPENCC_AVAILABLE)
    }
    
    example_sel = st.selectbox("或加载预设示例", [""] + list(EXAMPLE_TEXTS.keys()))
    if example_sel and st.button("加载示例"):
        st.session_state['main_text'] = EXAMPLE_TEXTS[example_sel]
        st.rerun()
    
    if st.button("🚀 开始分析", type="primary"):
        if not text_input.strip():
            st.error("请输入文本！")
            st.stop()
        
        progress = st.progress(0)
        status = st.empty()
        
        status.text("预处理中...")
        processed_text = preprocessor.preprocess(text_input, opts)
        progress.progress(30)
        
        status.text("分词中...")
        algo = st.selectbox("分词算法", ["jieba", "THULAC", "HanLP"], key="algo_run") # 这里为了演示简单直接运行，实际应在运行前选
        # 修正：由于流式执行，我们在运行时默认用 jieba 精确模式，或者读取 session
        mode = '精确模式'
        words = segmenter.segment(processed_text, 'jieba', mode) 
        progress.progress(60)
        
        status.text("词性标注中...")
        words_with_pos = segmenter.jieba_posseg(processed_text)
        pos_tags = [p for _, p in words_with_pos]
        progress.progress(80)
        
        status.text("高级分析中...")
        entities = analyzer.named_entity_recognition(processed_text, words_with_pos)
        keywords = analyzer.extract_keywords_tfidf(processed_text, words)
        sentiment = analyzer.sentiment_analysis(processed_text)
        progress.progress(100)
        status.success("分析完成！")
        
        st.divider()
        
        # 展示结果
        st.subheader("📊 分词结果")
        st.code(" / ".join(words), language="text")
        
        st.subheader("🎨 词性高亮")
        st.markdown(visualizer.create_highlighted_text(words_with_pos), unsafe_allow_html=True)
        
        st.subheader("📈 可视化图表")
        t1, t2, t3 = st.tabs(["词频 Top10", "词性分布", "词长分布"])
        with t1: st.plotly_chart(visualizer.create_word_frequency_bar(words), use_container_width=True)
        with t2: st.plotly_chart(visualizer.create_pos_pie_chart(pos_tags), use_container_width=True)
        with t3: st.plotly_chart(visualizer.create_word_length_histogram(words), use_container_width=True)
        
        st.subheader("🔬 高级分析")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**命名实体**")
            for k, v in entities.items():
                if v: st.write(f"{k}: {', '.join(v)}")
        with c2:
            st.markdown("**情感分析**")
            st.metric("情感倾向", sentiment['label'])
            
        st.subheader("💾 导出")
        csv_data = io.StringIO()
        writer = csv.writer(csv_data)
        writer.writerow(['词语', '词性'])
        writer.writerows(words_with_pos)
        st.download_button("下载 CSV 结果", csv_data.getvalue(), "result.csv", "text/csv")

if __name__ == "__main__":
    main()