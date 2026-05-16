import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from transformers import pipeline
import json
from datetime import datetime
import hashlib

st.set_page_config(
    page_title="电商评论情感分析与意见挖掘平台",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    :root {
        --primary: #6C63FF;
        --secondary: #4CAF50;
        --negative: #FF5252;
        --neutral: #FFC107;
        --bg-dark: #0E1117;
        --bg-card: #1E1E2E;
        --text-primary: #FFFFFF;
        --text-secondary: #A0A0B0;
    }

    * {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #0E1117 0%, #1a1a2e 50%, #16213e 100%);
    }

    .main-header {
        background: linear-gradient(90deg, #6C63FF, #8B5CF6, #A855F7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 2rem;
    }

    .card {
        background: rgba(30, 30, 46, 0.8);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid rgba(108, 99, 255, 0.2);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
    }

    .card-header {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 1rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid rgba(108, 99, 255, 0.2);
    }

    .card-icon {
        font-size: 1.5rem;
        background: linear-gradient(135deg, #6C63FF, #A855F7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .card-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: #FFFFFF;
    }

    .knowledge-tip {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 1.2rem;
        margin: 1rem 0;
        color: white;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        border-left: 4px solid #4CAF50;
    }

    .knowledge-tip strong {
        color: #FFFFFF;
        font-size: 1.1em;
        display: block;
        margin-bottom: 0.5rem;
    }

    .knowledge-tip p {
        margin: 0.5rem 0 0 0;
        line-height: 1.6;
        color: #F8F9FA;
    }

    .tooltip-container {
        display: inline-block;
        position: relative;
        cursor: help;
        text-decoration: underline;
        text-decoration-color: rgba(255,255,255,0.7);
        color: #FFD700;
    }

    .tooltip-text {
        visibility: hidden;
        width: 250px;
        background-color: #2D3748;
        color: #E2E8F0;
        text-align: center;
        border-radius: 8px;
        padding: 12px;
        position: absolute;
        z-index: 1000;
        bottom: 125%;
        left: 50%;
        transform: translateX(-50%);
        opacity: 0;
        transition: opacity 0.3s;
        font-size: 0.9em;
        line-height: 1.5;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        pointer-events: none;
    }

    .tooltip-text::after {
        content: "";
        position: absolute;
        top: 100%;
        left: 50%;
        margin-left: -5px;
        border-width: 5px;
        border-style: solid;
        border-color: #2D3748 transparent transparent transparent;
    }

    .tooltip-container:hover .tooltip-text {
        visibility: visible;
        opacity: 1;
    }

    .tooltip {
        position: relative;
        display: inline-block;
        cursor: help;
        border-bottom: 1px dotted #6C63FF;
    }

    .tooltip .tooltiptext {
        visibility: hidden;
        width: 220px;
        background-color: rgba(30, 30, 46, 0.98);
        color: #FFFFFF;
        text-align: center;
        border-radius: 8px;
        padding: 0.75rem;
        position: absolute;
        z-index: 1001;
        bottom: 150%;
        left: 50%;
        margin-left: -110px;
        opacity: 0;
        transition: opacity 0.3s;
        font-size: 0.85rem;
        border: 1px solid rgba(108, 99, 255, 0.4);
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }

    .tooltip:hover .tooltiptext {
        visibility: visible;
        opacity: 1;
    }

    .sentiment-positive { color: #4CAF50; font-weight: 600; }
    .sentiment-negative { color: #FF5252; font-weight: 600; }
    .sentiment-neutral { color: #FFC107; font-weight: 600; }

    .metric-card {
        background: linear-gradient(135deg, rgba(108, 99, 255, 0.2), rgba(168, 85, 247, 0.1));
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
        border: 1px solid rgba(108, 99, 255, 0.3);
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6C63FF, #A855F7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .metric-label {
        color: #A0A0B0;
        font-size: 0.85rem;
        margin-top: 0.25rem;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background-color: rgba(30, 30, 46, 0.5);
        padding: 0.5rem;
        border-radius: 12px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        color: #A0A0B0;
        font-weight: 500;
    }

    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(108, 99, 255, 0.2);
    }

    .stTabs [aria-selected="true"] {
        background-color: rgba(108, 99, 255, 0.4) !important;
        color: #FFFFFF !important;
    }

    div[data-baseweb="input"] > div {
        background-color: rgba(30, 30, 46, 0.8);
        border: 1px solid rgba(108, 99, 255, 0.3);
        border-radius: 12px;
    }

    .example-btn {
        background: linear-gradient(135deg, rgba(108, 99, 255, 0.3), rgba(168, 85, 247, 0.2));
        border: 1px solid rgba(108, 99, 255, 0.5);
        border-radius: 8px;
        padding: 0.5rem 1rem;
        color: #FFFFFF;
        cursor: pointer;
        transition: all 0.3s ease;
    }

    .example-btn:hover {
        background: linear-gradient(135deg, rgba(108, 99, 255, 0.5), rgba(168, 85, 247, 0.4));
        transform: translateY(-2px);
    }

    .insight-box {
        background: linear-gradient(135deg, rgba(76, 175, 80, 0.15), rgba(76, 175, 80, 0.05));
        border: 1px solid rgba(76, 175, 80, 0.3);
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
    }

    .warning-box {
        background: linear-gradient(135deg, rgba(255, 82, 82, 0.15), rgba(255, 82, 82, 0.05));
        border: 1px solid rgba(255, 82, 82, 0.3);
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
    }

    .info-box {
        background: linear-gradient(135deg, rgba(108, 99, 255, 0.15), rgba(108, 99, 255, 0.05));
        border: 1px solid rgba(108, 99, 255, 0.3);
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
    }

    .comparison-container {
        display: flex;
        gap: 1rem;
    }

    .comparison-box {
        flex: 1;
        padding: 1rem;
        border-radius: 12px;
        background: rgba(30, 30, 46, 0.6);
        border: 1px solid rgba(108, 99, 255, 0.2);
    }

    .tooltip {
        position: relative;
        display: inline-block;
        cursor: help;
        border-bottom: 1px dotted #6C63FF;
    }

    .tooltip .tooltiptext {
        visibility: hidden;
        width: 200px;
        background-color: rgba(30, 30, 46, 0.95);
        color: #FFFFFF;
        text-align: center;
        border-radius: 8px;
        padding: 0.5rem;
        position: absolute;
        z-index: 1;
        bottom: 125%;
        left: 50%;
        margin-left: -100px;
        opacity: 0;
        transition: opacity 0.3s;
        font-size: 0.8rem;
        border: 1px solid rgba(108, 99, 255, 0.3);
    }

    .tooltip:hover .tooltiptext {
        visibility: visible;
        opacity: 1;
    }

    .progress-container {
        background: rgba(30, 30, 46, 0.5);
        border-radius: 8px;
        padding: 0.25rem;
        margin: 0.5rem 0;
    }

    .progress-bar {
        height: 8px;
        border-radius: 4px;
        transition: width 0.5s ease;
    }

    .summary-card {
        background: linear-gradient(135deg, rgba(108, 99, 255, 0.2), rgba(168, 85, 247, 0.1));
        border: 2px solid rgba(108, 99, 255, 0.4);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 1rem 0;
    }

    .summary-card h3 {
        background: linear-gradient(135deg, #6C63FF, #A855F7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }

    footer {
        text-align: center;
        padding: 2rem 0;
        color: #A0A0B0;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_sentiment_analyzer():
    try:
        return pipeline(
            "sentiment-analysis",
            model="lxyuan/distilbert-base-multilingual-cased-sentiments-student",
            device=-1
        )
    except Exception as e:
        st.error(f"模型加载失败: {str(e)}")
        return None


def get_contrast_color(sentiment):
    colors = {
        "POSITIVE": "#4CAF50",
        "NEGATIVE": "#FF5252",
        "NEUTRAL": "#FFC107"
    }
    return colors.get(sentiment.upper(), "#6C63FF")


def create_gauge_chart(value, title, min_val=0, max_val=100):
    if value <= 33:
        color = "#FF5252"
    elif value <= 66:
        color = "#FFC107"
    else:
        color = "#4CAF50"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={
            'axis': {'range': [min_val, max_val], 'tickwidth': 0},
            'bar': {'color': color, 'thickness': 0.3},
            'bgcolor': 'rgba(30, 30, 46, 0.8)',
            'borderwidth': 0,
            'steps': [
                {'range': [0, 33], 'color': 'rgba(255, 82, 82, 0.3)'},
                {'range': [33, 66], 'color': 'rgba(255, 193, 7, 0.3)'},
                {'range': [66, 100], 'color': 'rgba(76, 175, 80, 0.3)'}
            ],
            'threshold': {
                'line': {'color': '#FFFFFF', 'width': 2},
                'thickness': 0.8,
                'value': value
            }
        },
        title={'text': title, 'font': {'color': '#FFFFFF', 'size': 14}},
        number={'font': {'color': color, 'size': 28, 'family': 'Inter'}}
    ))

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=200,
        margin=dict(l=20, r=20, t=50, b=20),
        font={'family': 'Inter'}
    )
    return fig


def create_sentiment_pie_chart(positive, negative, neutral):
    labels = ['正面', '负面', '中性']
    values = [positive, negative, neutral]
    colors = ['#4CAF50', '#FF5252', '#FFC107']

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        marker=dict(colors=colors, line=dict(color='#1E1E2E', width=2)),
        textinfo='percent+label',
        textfont=dict(color='#FFFFFF', size=12, family='Inter'),
        hole=0.5,
        hovertemplate="<b>%{label}</b><br>数量: %{value}<br>占比: %{percent}<extra></extra>"
    )])

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5,
            font=dict(color='#A0A0B0')
        ),
        height=300,
        margin=dict(l=20, r=20, t=20, b=60),
        hovermode='closest'
    )
    return fig


def create_category_sentiment_bar(category_data):
    categories = list(category_data.keys())
    positive = [category_data[c]['positive'] for c in categories]
    negative = [category_data[c]['negative'] for c in categories]
    neutral = [category_data[c]['neutral'] for c in categories]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='正面',
        x=categories,
        y=positive,
        marker_color='#4CAF50',
        marker_line_color='#1E1E2E',
        marker_line_width=1,
        hovertemplate="<b>%{x}</b><br>正面: %{y}<extra></extra>"
    ))
    fig.add_trace(go.Bar(
        name='负面',
        x=categories,
        y=negative,
        marker_color='#FF5252',
        marker_line_color='#1E1E2E',
        marker_line_width=1,
        hovertemplate="<b>%{x}</b><br>负面: %{y}<extra></extra>"
    ))
    fig.add_trace(go.Bar(
        name='中性',
        x=categories,
        y=neutral,
        marker_color='#FFC107',
        marker_line_color='#1E1E2E',
        marker_line_width=1,
        hovertemplate="<b>%{x}</b><br>中性: %{y}<extra></extra>"
    ))

    fig.update_layout(
        barmode='group',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(30, 30, 46, 0.5)',
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(color='#A0A0B0')
        ),
        xaxis=dict(
            title='',
            tickfont=dict(color='#A0A0B0'),
            gridcolor='rgba(108, 99, 255, 0.1)'
        ),
        yaxis=dict(
            title='',
            tickfont=dict(color='#A0A0B0'),
            gridcolor='rgba(108, 99, 255, 0.1)'
        ),
        height=300,
        margin=dict(l=20, r=20, t=20, b=60),
        font={'family': 'Inter'},
        hovermode='closest'
    )
    return fig


def analyze_text(text, analyzer):
    if analyzer is None:
        return None

    try:
        result = analyzer(text[:512])[0]
        label = result['label'].upper()
        score = result['score']

        if label == 'POSITIVE':
            if score < 0.6:
                final_label = 'NEUTRAL'
                confidence = score * 100
            else:
                final_label = 'POSITIVE'
                confidence = score * 100
        elif label == 'NEGATIVE':
            if score < 0.6:
                final_label = 'NEUTRAL'
                confidence = score * 100
            else:
                final_label = 'NEGATIVE'
                confidence = score * 100
        else:
            final_label = label
            confidence = score * 100

        return {
            'label': final_label,
            'confidence': confidence,
            'raw_label': result['label'],
            'raw_score': result['score']
        }
    except Exception as e:
        st.error(f"分析失败: {str(e)}")
        return None


def generate_mock_reviews():
    categories = ['手机', '电脑', '耳机', '相机', '平板']
    reviews = []

    templates = {
        '手机': [
            ("屏幕清晰度很高，拍照效果很棒！", "positive", "手机"),
            ("电池续航太差了，一天要充两次电", "negative", "手机"),
            ("性价比一般，功能中规中矩", "neutral", "手机"),
            ("外观设计很漂亮，但是发热严重", "negative", "手机"),
            ("系统流畅度不错，就是内存太小了", "neutral", "手机"),
        ],
        '电脑': [
            ("运行速度很快，办公游戏都不错", "positive", "电脑"),
            ("风扇噪音太大了，影响使用体验", "negative", "电脑"),
            ("散热性能一般，长时间使用会卡顿", "neutral", "电脑"),
            ("轻薄便携，续航能力很强", "positive", "电脑"),
            ("屏幕素质很高，色彩还原准确", "positive", "电脑"),
        ],
        '耳机': [
            ("音质清晰，降噪效果很好", "positive", "耳机"),
            ("佩戴不舒服，耳朵疼", "negative", "耳机"),
            ("续航还行，音质对得起价格", "neutral", "耳机"),
            ("连接稳定，没有断连过", "positive", "耳机"),
            ("做工一般，有塑料感", "neutral", "耳机"),
        ],
        '相机': [
            ("拍照效果专业，视频功能强大", "positive", "相机"),
            ("对焦速度太慢，容易错过瞬间", "negative", "相机"),
            ("操作复杂，需要学习成本", "neutral", "相机"),
            ("成像质量很高，色彩很讨喜", "positive", "相机"),
            ("电池不耐用，外出需要带备用电池", "negative", "相机"),
        ],
        '平板': [
            ("看剧上网课很舒服，屏幕够大", "positive", "平板"),
            ("太重了，躺着拿着很累", "negative", "平板"),
            ("日常使用够用，别指望玩游戏", "neutral", "平板"),
            ("手写笔很跟手，记笔记很方便", "positive", "平板"),
            ("音质一般，没有期待中那么好", "neutral", "平板"),
        ]
    }

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for category in categories:
        for text, sentiment, cat in templates[category]:
            reviews.append({
                'text': text,
                'category': cat,
                'timestamp': timestamp,
                'expected_sentiment': sentiment
            })

    np.random.shuffle(reviews)
    return reviews[:15]


def render_knowledge_center():
    st.markdown('<h1 class="main-header">🧠 情感分析知识中心</h1>', unsafe_allow_html=True)

    with st.container():
        st.markdown("""
        <div class="card">
            <div class="card-header">
                <span class="card-icon">📚</span>
                <span class="card-title">1.1 情感分析基础概念</span>
            </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("""
            <div class="info-box">
                <strong style="color: #6C63FF;">📖 定义</strong>
                <p style="color: #A0A0B0; margin-top: 0.5rem;">
                    情感分析（Sentiment Analysis）又称<span class="tooltip">观点挖掘<span class="tooltiptext">Opinion Mining - 从文本中自动提取和分析观点的技术</span></span>，
                    旨在从文本中分析人们关于主题或实体的评价、观点或态度。
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="info-box">
                <strong style="color: #6C63FF;">🎯 核心任务</strong>
                <ul style="color: #A0A0B0; margin-top: 0.5rem; padding-left: 1.5rem;">
                    <li><strong>情感分类：</strong>主客观识别、情感极性判断（正面/负面/中性）、情感强度判断</li>
                    <li><strong>情感信息抽取：</strong>评价词抽取、评价搭配抽取、观点持有者抽取</li>
                    <li><strong>情感相关任务：</strong>观点摘要、辩论立场检测、垃圾评论检测</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="knowledge-tip">
                <strong>💡 知识小贴士</strong>
                <p style="margin-top: 0.5rem;">
                    情感分析不仅判断"好"或"坏"，还能识别<span class="tooltip">情感强度<span class="tooltiptext">如"不错"(弱正面) vs "太棒了"(强正面)</span></span>
                    和<span class="tooltip">复杂情绪<span class="tooltiptext">如讽刺、反讽等修辞手法</span></span>。
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="warning-box">
                <strong style="color: #FF5252;">⚠️ 技术挑战</strong>
                <p style="color: #A0A0B0; margin-top: 0.5rem;">
                    隐式情感识别需要<span class="tooltip">常识推理<span class="tooltiptext">如"手机半小时就没电"暗示负面评价</span></span>，
                    占句子级情感分析约30%，是当前研究难点。
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    with st.container():
        st.markdown("""
        <div class="card">
            <div class="card-header">
                <span class="card-icon">🧠</span>
                <span class="card-title">1.2 情感模型分类</span>
            </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("""
            <div class="info-box">
                <strong style="color: #6C63FF;">📝 观点模型</strong>
                <ul style="color: #A0A0B0; margin-top: 0.5rem; padding-left: 1.5rem;">
                    <li><strong>常规型观点</strong> vs <strong>比较型观点</strong></li>
                    <li><strong>显式观点：</strong>直接表达情感，如"太棒了"、"垃圾"</li>
                    <li><strong>隐式观点：</strong>客观事实中蕴含情感，如"续航仅2小时"</li>
                    <li><strong>理性情感</strong>：基于客观事实的理性推理</li>
                    <li><strong>感性情感</strong>：主观强烈的感情表达</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="info-box">
                <strong style="color: #6C63FF;">🎭 情绪模型</strong>
                <p style="color: #A0A0B0; margin-top: 0.5rem;">
                    <strong>Plutchik情绪轮</strong>提出8种基本情绪：
                </p>
                <div style="display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.75rem;">
                    <span style="background: rgba(76, 175, 80, 0.3); padding: 0.25rem 0.75rem; border-radius: 20px; color: #4CAF50; font-size: 0.85rem;">高兴</span>
                    <span style="background: rgba(255, 82, 82, 0.3); padding: 0.25rem 0.75rem; border-radius: 20px; color: #FF5252; font-size: 0.85rem;">悲伤</span>
                    <span style="background: rgba(255, 82, 82, 0.3); padding: 0.25rem 0.75rem; border-radius: 20px; color: #FF5252; font-size: 0.85rem;">愤怒</span>
                    <span style="background: rgba(156, 39, 176, 0.3); padding: 0.25rem 0.75rem; border-radius: 20px; color: #9C27B0; font-size: 0.85rem;">恐惧</span>
                    <span style="background: rgba(33, 150, 243, 0.3); padding: 0.25rem 0.75rem; border-radius: 20px; color: #2196F3; font-size: 0.85rem;">信任</span>
                    <span style="background: rgba(76, 175, 80, 0.3); padding: 0.25rem 0.75rem; border-radius: 20px; color: #4CAF50; font-size: 0.85rem;">厌恶</span>
                    <span style="background: rgba(255, 193, 7, 0.3); padding: 0.25rem 0.75rem; border-radius: 20px; color: #FFC107; font-size: 0.85rem;">诧异</span>
                    <span style="background: rgba(108, 99, 255, 0.3); padding: 0.25rem 0.75rem; border-radius: 20px; color: #6C63FF; font-size: 0.85rem;">期望</span>
                </div>
                <p style="color: #A0A0B0; margin-top: 0.75rem; font-size: 0.9rem;">
                    <strong>情绪强度梯度：</strong>宁静 → 高兴 → 狂喜（强度递增）
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    with st.container():
        st.markdown("""
        <div class="card">
            <div class="card-header">
                <span class="card-icon">🔬</span>
                <span class="card-title">1.3 情感分析粒度</span>
            </div>
        """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns([1, 1, 1])

        with col1:
            st.markdown("""
            <div class="metric-card">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">📄</div>
                <div style="color: #6C63FF; font-weight: 600;">篇章级</div>
                <div style="color: #A0A0B0; font-size: 0.85rem; margin-top: 0.5rem;">
                    对整个文档进行情感分析，适用于长文本整体评价
                </div>
                <div style="margin-top: 0.75rem;">
                    <span style="background: rgba(76, 175, 80, 0.2); color: #4CAF50; padding: 0.25rem 0.5rem; border-radius: 4px; font-size: 0.75rem;">优点：上下文丰富</span>
                    <span style="background: rgba(255, 82, 82, 0.2); color: #FF5252; padding: 0.25rem 0.5rem; border-radius: 4px; font-size: 0.75rem;">缺点：粒度粗</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="metric-card">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">💬</div>
                <div style="color: #6C63FF; font-weight: 600;">句子级</div>
                <div style="color: #A0A0B0; font-size: 0.85rem; margin-top: 0.5rem;">
                    对单个句子进行情感分析，更精细化
                </div>
                <div style="margin-top: 0.75rem;">
                    <span style="background: rgba(76, 175, 80, 0.2); color: #4CAF50; padding: 0.25rem 0.5rem; border-radius: 4px; font-size: 0.75rem;">优点：粒度适中</span>
                    <span style="background: rgba(255, 193, 7, 0.2); color: #FFC107; padding: 0.25rem 0.5rem; border-radius: 4px; font-size: 0.75rem;">挑战：隐式情感高</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
            <div class="metric-card">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">🎯</div>
                <div style="color: #6C63FF; font-weight: 600;">属性级</div>
                <div style="color: #A0A0B0; font-size: 0.85rem; margin-top: 0.5rem;">
                    针对特定属性的情感分析，如"电池续航好，但屏幕差"
                </div>
                <div style="margin-top: 0.75rem;">
                    <span style="background: rgba(76, 175, 80, 0.2); color: #4CAF50; padding: 0.25rem 0.5rem; border-radius: 4px; font-size: 0.75rem;">优点：最细粒度</span>
                    <span style="background: rgba(255, 82, 82, 0.2); color: #FF5252; padding: 0.25rem 0.5rem; border-radius: 4px; font-size: 0.75rem;">挑战：技术难度高</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="knowledge-tip" style="margin-top: 1rem;">
            <strong>💡 实验观察指南</strong>
            <p style="margin-top: 0.5rem;">
                观察不同粒度的分析结果：篇章级分析可能因为整体正面而忽略局部负面；
                句子级分析面临隐式情感识别的挑战（约30%的句子级情感为隐式）；
                属性级分析能够精确定位"哪个方面好/差"，但需要更复杂的模型支持。
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    with st.container():
        st.markdown("""
        <div class="card">
            <div class="card-header">
                <span class="card-icon">⚙️</span>
                <span class="card-title">1.4 技术挑战与解决方案</span>
            </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("""
            <div class="warning-box">
                <strong style="color: #FF5252;">🔴 隐式情感识别</strong>
                <p style="color: #A0A0B0; margin-top: 0.5rem;">
                    <strong>问题：</strong>需要常识推理，占句子级情感分析约30%<br>
                    <strong>示例：</strong>"手机半小时就没电" → 隐含负面评价
                </p>
                <p style="color: #4CAF50; margin-top: 0.5rem;">
                    <strong>解决方案：</strong>结合外部知识图谱、预训练语言模型
                </p>
            </div>

            <div class="info-box">
                <strong style="color: #6C63FF;">🔴 情感强度量化</strong>
                <p style="color: #A0A0B0; margin-top: 0.5rem;">
                    <strong>问题：</strong>如何量化"不错"和"太棒了"的强度差异？<br>
                    <strong>方案：</strong>使用1-5分制或概率置信度表示强度
                </p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="info-box">
                <strong style="color: #6C63FF;">🟢 多任务联合学习</strong>
                <p style="color: #A0A0B0; margin-top: 0.5rem;">
                    <strong>挑战：</strong>情感抽取与分类任务相互关联<br>
                    <strong>方案：</strong>端到端统一框架，共享表示学习
                </p>
            </div>

            <div class="insight-box">
                <strong style="color: #4CAF50;">💡 前沿方向</strong>
                <ul style="color: #A0A0B0; margin-top: 0.5rem; padding-left: 1.5rem;">
                    <li>大模型在情感分析中的应用</li>
                    <li>多模态情感分析（文本+图像+语音）</li>
                    <li>跨语言情感分析</li>
                    <li>动态情感追踪与预测</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <div class="summary-card">
        <h3>📋 知识总结卡片</h3>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 1rem;">
            <div style="background: rgba(108, 99, 255, 0.1); padding: 1rem; border-radius: 8px;">
                <strong style="color: #6C63FF;">核心定义</strong>
                <p style="color: #A0A0B0; font-size: 0.9rem; margin-top: 0.5rem;">
                    情感分析是从文本中提取、分析和理解人们观点、情绪和态度的技术
                </p>
            </div>
            <div style="background: rgba(76, 175, 80, 0.1); padding: 1rem; border-radius: 8px;">
                <strong style="color: #4CAF50;">分析粒度</strong>
                <p style="color: #A0A0B0; font-size: 0.9rem; margin-top: 0.5rem;">
                    篇章级 → 句子级 → 属性级（粒度越细，信息越精准）
                </p>
            </div>
            <div style="background: rgba(255, 193, 7, 0.1); padding: 1rem; border-radius: 8px;">
                <strong style="color: #FFC107;">主要挑战</strong>
                <p style="color: #A0A0B0; font-size: 0.9rem; margin-top: 0.5rem;">
                    隐式情感识别、情感强度量化、多任务联合学习
                </p>
            </div>
            <div style="background: rgba(255, 82, 82, 0.1); padding: 1rem; border-radius: 8px;">
                <strong style="color: #FF5252;">应用价值</strong>
                <p style="color: #A0A0B0; font-size: 0.9rem; margin-top: 0.5rem;">
                    产品改进、危机预警、用户反馈分析、舆情监控
                </p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_basic_sentiment_analysis():
    st.markdown('<h1 class="main-header">🎯 基础情感分类与置信度量化</h1>', unsafe_allow_html=True)

    analyzer = load_sentiment_analyzer()

    with st.container():
        st.markdown("""
        <div class="card">
            <div class="card-header">
                <span class="card-icon">💡</span>
                <span class="card-title">单文本情感分析</span>
            </div>

            <div class="knowledge-tip">
                <strong>📖 任务说明</strong>
                <p style="margin-top: 0.5rem;">
                    输入一段商品评论文本，模型将分析其情感极性（正面/负面/中性）并给出置信度。
                    <span class="tooltip">置信度<span class="tooltiptext">模型对分类结果的确定程度，范围0-100%</span></span>
                    反映模型对预测结果的<span class="tooltip">可靠程度<span class="tooltiptext">高置信度(>80%)结果更可靠，低置信度可能需要人工复核</span></span>。
                </p>
            </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns([3, 1])

        with col1:
            input_text = st.text_area(
                "请输入待分析的评论文本",
                placeholder="例如：这款手机拍照效果很好，但是电池续航不太理想...",
                height=120,
                key="single_text_input"
            )

            char_count = len(input_text)
            st.markdown(f"""
            <div style="display: flex; justify-content: space-between; color: #A0A0B0; font-size: 0.85rem; margin-top: 0.5rem;">
                <span>字数统计: {char_count}</span>
                <span>分析字数上限: 512</span>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            col1_btn, col2_btn = st.columns(2)

            with col1_btn:
                if st.button("清空", key="clear_btn", use_container_width=True):
                    st.session_state.single_text_input = ""
                    st.rerun()

            with col2_btn:
                if st.button("分析", key="analyze_btn", use_container_width=True, type="primary"):
                    pass

        st.markdown("</div>", unsafe_allow_html=True)

    if input_text and analyzer:
        with st.spinner("正在进行情感分析..."):
            result = analyze_text(input_text, analyzer)

        if result:
            st.markdown("---")

            col1, col2, col3, col4 = st.columns([1, 1, 1, 1])

            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">情感极性</div>
                    <div class="metric-value" style="font-size: 1.5rem;">
                        {"✅" if result['label'] == 'POSITIVE' else "❌" if result['label'] == 'NEGATIVE' else "⚠️"}
                        {result['label']}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                confidence = result['confidence']
                confidence_color = "#4CAF50" if confidence > 66 else "#FFC107" if confidence > 33 else "#FF5252"
                confidence_label = "高置信度" if confidence > 66 else "中等置信度" if confidence > 33 else "低置信度"

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">置信度</div>
                    <div class="metric-value" style="color: {confidence_color};">
                        {confidence:.1f}%
                    </div>
                    <div style="color: {confidence_color}; font-size: 0.85rem;">{confidence_label}</div>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                raw_label_map = {'POSITIVE': '正面', 'NEGATIVE': '负面', 'NEUTRAL': '中性'}
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">模型原始输出</div>
                    <div style="color: #A0A0B0; font-size: 0.9rem; margin-top: 0.5rem;">
                        {raw_label_map.get(result['raw_label'], result['raw_label'])}
                    </div>
                    <div style="color: #6C63FF; font-size: 0.85rem;">得分: {result['raw_score']:.4f}</div>
                </div>
                """, unsafe_allow_html=True)

            with col4:
                reliability = "高" if result['confidence'] > 80 else "中等" if result['confidence'] > 50 else "低"
                reliability_color = "#4CAF50" if reliability == "高" else "#FFC107" if reliability == "中等" else "#FF5252"
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">结果可靠性</div>
                    <div style="color: {reliability_color}; font-size: 1.25rem; font-weight: 600; margin-top: 0.5rem;">
                        {reliability}
                    </div>
                    <div style="color: #A0A0B0; font-size: 0.8rem;">建议人工复核</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("---")

            col_gauge, col_desc = st.columns([1, 1])

            with col_gauge:
                gauge_fig = create_gauge_chart(result['confidence'], "置信度仪表盘")
                st.plotly_chart(gauge_fig, use_container_width=True)

            with col_desc:
                st.markdown(f"""
                <div class="card">
                    <div class="card-header">
                        <span class="card-icon">📊</span>
                        <span class="card-title">结果解读</span>
                    </div>

                    <div style="color: #A0A0B0; line-height: 1.8;">
                        <p>
                            <strong style="color: {get_contrast_color(result['label'])};">
                                ▸ 情感分类：{result['label']}
                            </strong>
                        </p>
                        <p>
                            <strong>置信度：{result['confidence']:.1f}%</strong>
                            {"（模型对此判断非常有信心）" if result['confidence'] > 80 else "（模型对此判断有一定信心）" if result['confidence'] > 50 else "（模型对此判断信心不足，建议人工复核）"}
                        </p>
                        <p>
                            <strong>原始模型输出：</strong>{result['raw_label']} (得分: {result['raw_score']:.4f})
                        </p>
                    </div>

                    <div class="knowledge-tip" style="margin-top: 1rem;">
                        <strong>💡 置信度知识小贴士</strong>
                        <p style="margin-top: 0.5rem;">
                            置信度反映模型对分类结果的<span class="tooltip">确定程度<span class="tooltiptext">基于模型学习到的模式和特征给出的概率估计</span></span>。
                            高置信度（>80%）结果更可靠；低置信度（<50%）可能需要结合上下文或人工判断。
                        </p>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""
            <div class="insight-box">
                <strong style="color: #4CAF50;">💡 实验观察指南</strong>
                <p style="color: #A0A0B0; margin-top: 0.5rem;">
                    <strong>观察要点：</strong>尝试输入不同情感强度的文本（如"不错"vs"太棒了"），观察置信度变化。
                    显式情感词（如"很棒"、"垃圾"）通常获得更高置信度；
                    隐式情感或中性描述可能获得较低置信度。
                </p>
            </div>
            """, unsafe_allow_html=True)

    else:
        if not analyzer:
            st.error("模型加载失败，请检查网络连接后刷新页面重试。")
        else:
            st.info("👆 请在上方输入待分析的评论文本，点击「分析」按钮开始情感分析。")


def render_explicit_vs_implicit():
    st.markdown('<h1 class="main-header">👀 显式情感 vs. 隐式情感识别</h1>', unsafe_allow_html=True)

    analyzer = load_sentiment_analyzer()

    DEFAULT_EXPLICIT = "这屏幕画质太垃圾了，完全没法看"
    DEFAULT_IMPLICIT = "在太阳底下根本看不清屏幕"
    DEFAULT_EXPLICIT_POS = "手机太棒了，性能强劲拍照超清晰"
    DEFAULT_IMPLICIT_POS = "手机只有182g，非常轻便"

    def set_explicit_negative():
        st.session_state.explicit_input_value = DEFAULT_EXPLICIT

    def set_explicit_positive():
        st.session_state.explicit_input_value = DEFAULT_EXPLICIT_POS

    def set_implicit_negative():
        st.session_state.implicit_input_value = DEFAULT_IMPLICIT

    def set_implicit_positive():
        st.session_state.implicit_input_value = DEFAULT_IMPLICIT_POS

    if 'explicit_input_value' not in st.session_state:
        st.session_state.explicit_input_value = DEFAULT_EXPLICIT
    if 'implicit_input_value' not in st.session_state:
        st.session_state.implicit_input_value = DEFAULT_IMPLICIT

    with st.container():
        st.markdown("""
        <div class="card">
            <div class="card-header">
                <span class="card-icon">📖</span>
                <span class="card-title">情感表达对比分析</span>
            </div>

            <div class="knowledge-tip">
                <strong>📖 任务说明</strong>
                <p style="margin-top: 0.5rem;">
                    对比分析<span class="tooltip">显式情感<span class="tooltiptext">直接使用情感词表达态度，如"太棒了"、"垃圾"</span></span>和
                    <span class="tooltip">隐式情感<span class="tooltiptext">通过客观描述暗示情感，如"半小时就没电了"暗示负面</span></span>的识别差异。
                    显式情感使用明显情感词直接表达，而隐式情感则蕴含在客观事实描述中。
                </p>
            </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("""
            <div style="background: linear-gradient(135deg, rgba(76, 175, 80, 0.15), rgba(76, 175, 80, 0.05));
                        border: 1px solid rgba(76, 175, 80, 0.3);
                        border-radius: 12px; padding: 1rem; margin-bottom: 1rem;">
                <strong style="color: #4CAF50;">☀️ 显式情感评价</strong>
                <div style="color: #A0A0B0; font-size: 0.85rem;">直接表达情感（含明显褒贬词）</div>
            </div>
            """, unsafe_allow_html=True)

            explicit_text = st.text_area(
                "输入显式情感评价",
                value=st.session_state.explicit_input_value,
                placeholder="例如：这屏幕画质太垃圾了，完全没法看",
                height=100,
                key="explicit_text_area"
            )

            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                st.button("📝 负面示例", key="explicit_neg_btn", use_container_width=True, on_click=set_explicit_negative)
            with col_btn2:
                st.button("✨ 正面示例", key="explicit_pos_btn", use_container_width=True, on_click=set_explicit_positive)

        with col2:
            st.markdown("""
            <div style="background: linear-gradient(135deg, rgba(255, 193, 7, 0.15), rgba(255, 193, 7, 0.05));
                        border: 1px solid rgba(255, 193, 7, 0.3);
                        border-radius: 12px; padding: 1rem; margin-bottom: 1rem;">
                <strong style="color: #FFC107;">🌙 隐式客观描述</strong>
                <div style="color: #A0A0B0; font-size: 0.85rem;">客观事实中蕴含情感</div>
            </div>
            """, unsafe_allow_html=True)

            implicit_text = st.text_area(
                "输入隐式情感评价",
                value=st.session_state.implicit_input_value,
                placeholder="例如：在太阳底下根本看不清屏幕",
                height=100,
                key="implicit_text_area"
            )

            col_btn3, col_btn4 = st.columns(2)
            with col_btn3:
                st.button("📝 负面示例", key="implicit_neg_btn", use_container_width=True, on_click=set_implicit_negative)
            with col_btn4:
                st.button("✨ 正面示例", key="implicit_pos_btn", use_container_width=True, on_click=set_implicit_positive)

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    if st.button("🔍 开始对比分析", key="compare_btn", type="primary"):
        if not analyzer:
            st.error("模型加载失败，请检查网络连接后刷新页面重试。")
        else:
            if not explicit_text and not implicit_text:
                st.warning("请至少输入一个待分析的文本")
            else:
                with st.spinner("正在进行对比分析..."):
                    explicit_result = analyze_text(explicit_text, analyzer) if explicit_text else None
                    implicit_result = analyze_text(implicit_text, analyzer) if implicit_text else None

                if explicit_text:
                    with st.container():
                        col1, col2 = st.columns([1, 2])

                        with col1:
                            st.markdown("""
                            <div class="metric-card">
                                <div class="metric-label">显式情感分析结果</div>
                                <div style="margin-top: 1rem;">
                                    <div class="metric-value" style="font-size: 1.5rem; color: """ + get_contrast_color(explicit_result['label'] if explicit_result else 'NEUTRAL') + """;">
                                        """ + (explicit_result['label'] if explicit_result else 'N/A') + """
                                    </div>
                                    <div style="color: #A0A0B0; margin-top: 0.5rem;">
                                        置信度: """ + (f"{explicit_result['confidence']:.1f}%" if explicit_result else 'N/A') + """
                                    </div>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                        with col2:
                            if explicit_result:
                                gauge_fig = create_gauge_chart(explicit_result['confidence'], "显式情感置信度")
                                st.plotly_chart(gauge_fig, use_container_width=True)

                if implicit_text:
                    with st.container():
                        col1, col2 = st.columns([1, 2])

                        with col1:
                            st.markdown("""
                            <div class="metric-card">
                                <div class="metric-label">隐式情感分析结果</div>
                                <div style="margin-top: 1rem;">
                                    <div class="metric-value" style="font-size: 1.5rem; color: """ + get_contrast_color(implicit_result['label'] if implicit_result else 'NEUTRAL') + """;">
                                        """ + (implicit_result['label'] if implicit_result else 'N/A') + """
                                    </div>
                                    <div style="color: #A0A0B0; margin-top: 0.5rem;">
                                        置信度: """ + (f"{implicit_result['confidence']:.1f}%" if implicit_result else 'N/A') + """
                                    </div>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                        with col2:
                            if implicit_result:
                                gauge_fig = create_gauge_chart(implicit_result['confidence'], "隐式情感置信度")
                                st.plotly_chart(gauge_fig, use_container_width=True)

                st.markdown("---")

                with st.container():
                    st.markdown("""
                    <div class="card">
                        <div class="card-header">
                            <span class="card-icon">🎓</span>
                            <span class="card-title">动态知识面板</span>
                        </div>
                    """, unsafe_allow_html=True)

                    col1, col2, col3 = st.columns([1, 1, 1])

                    with col1:
                        st.markdown("""
                        <div class="info-box">
                            <strong style="color: #6C63FF;">显式情感</strong>
                            <p style="color: #A0A0B0; font-size: 0.9rem; margin-top: 0.5rem;">
                                使用<span class="tooltip">明显情感词<span class="tooltiptext">如"太棒了"、"很垃圾"、"喜欢"、"讨厌"</span></span>直接表达
                            </p>
                            <p style="color: #4CAF50; font-size: 0.85rem; margin-top: 0.5rem;">
                                ✅ 特征词明显，模型易识别
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

                    with col2:
                        st.markdown("""
                        <div class="warning-box">
                            <strong style="color: #FF5252;">隐式情感</strong>
                            <p style="color: #A0A0B0; font-size: 0.9rem; margin-top: 0.5rem;">
                                通过<span class="tooltip">客观描述<span class="tooltiptext">如"半小时就没电"、"屏幕看不清"</span></span>暗示情感
                            </p>
                            <p style="color: #FFC107; font-size: 0.85rem; margin-top: 0.5rem;">
                                ⚠️ 需要常识推理，识别难度大
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

                    with col3:
                        st.markdown("""
                        <div class="insight-box">
                            <strong style="color: #4CAF50;">技术挑战</strong>
                            <p style="color: #A0A0B0; font-size: 0.9rem; margin-top: 0.5rem;">
                                隐式情感识别需要<span class="tooltip">常识推理<span class="tooltiptext">理解"半小时没电"意味着电池差的背景知识</span></span>
                            </p>
                            <p style="color: #A0A0B0; font-size: 0.85rem; margin-top: 0.5rem;">
                                占句子级情感分析约30%
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("</div>", unsafe_allow_html=True)

                st.markdown("""
                <div class="insight-box">
                    <strong style="color: #4CAF50;">💡 实验观察指南</strong>
                    <p style="color: #A0A0B0; margin-top: 0.5rem;">
                        <strong>对比观察：</strong>分别输入显式和隐式的正面/负面示例，观察置信度差异。
                        通常显式情感因为有明显的情感词，获得的置信度更高；
                        而隐式情感因为需要推理，置信度可能较低。
                        尝试用隐式方式描述负面（如"手机200g太重了"），观察模型是否能正确识别。
                    </p>
                </div>
                """, unsafe_allow_html=True)

    if not explicit_text and not implicit_text:
        st.info("👆 请在上方输入待分析的评论文本，点击「开始对比分析」按钮进行显式与隐式情感对比分析。")


def render_sentiment_dashboard():
    st.markdown('<h1 class="main-header">📊 舆情挖掘与可视化仪表盘</h1>', unsafe_allow_html=True)

    analyzer = load_sentiment_analyzer()

    if 'reviews_data' not in st.session_state:
        st.session_state.reviews_data = None

    with st.container():
        st.markdown("""
        <div class="card">
            <div class="card-header">
                <span class="card-icon">📈</span>
                <span class="card-title">批量情感分析与可视化</span>
            </div>

            <div class="knowledge-tip">
                <strong>📖 任务说明</strong>
                <p style="margin-top: 0.5rem;">
                    批量分析商品评论数据，生成情感分布图表和商业洞察。
                    <span class="tooltip">意见挖掘<span class="tooltiptext">Opinion Mining - 将单句情感分析扩展到大规模语料分析</span></span>
                    为产品改进、危机预警提供数据支持。
                </p>
            </div>
        """, unsafe_allow_html=True)

    col_btn_gen, _ = st.columns([1, 2])
    with col_btn_gen:
        if st.button("📊 生成测试舆情数据", key="generate_data_btn", use_container_width=True, type="primary"):
            st.session_state.reviews_data = generate_mock_reviews()
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.reviews_data is None:
        st.info("👆 点击上方「生成测试舆情数据」按钮开始批量分析演示")

    if st.session_state.reviews_data:
        reviews = st.session_state.reviews_data

        if st.button("🔍 开始批量情感分析", key="batch_analyze_btn", type="primary"):
            with st.spinner("正在进行批量情感分析，请稍候..."):
                for review in reviews:
                    result = analyze_text(review['text'], analyzer)
                    if result:
                        review['sentiment'] = result['label']
                        review['confidence'] = result['confidence']
                    else:
                        review['sentiment'] = 'NEUTRAL'
                        review['confidence'] = 50.0

            st.success("批量分析完成！")

        if all('sentiment' in r for r in reviews):
            positive_count = sum(1 for r in reviews if r['sentiment'] == 'POSITIVE')
            negative_count = sum(1 for r in reviews if r['sentiment'] == 'NEGATIVE')
            neutral_count = sum(1 for r in reviews if r['sentiment'] == 'NEUTRAL')
            total = len(reviews)

            sentiment_score = (positive_count - negative_count) / total

            st.markdown("---")

            col1, col2, col3, col4 = st.columns([1, 1, 1, 1])

            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">总评论数</div>
                    <div class="metric-value">{total}</div>
                    <div style="color: #A0A0B0; font-size: 0.85rem;">测试数据</div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">正面评价</div>
                    <div class="metric-value" style="color: #4CAF50;">{positive_count}</div>
                    <div style="color: #4CAF50; font-size: 0.85rem;">{positive_count/total*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">负面评价</div>
                    <div class="metric-value" style="color: #FF5252;">{negative_count}</div>
                    <div style="color: #FF5252; font-size: 0.85rem;">{negative_count/total*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

            with col4:
                sentiment_status = "良好" if sentiment_score > 0.2 else "一般" if sentiment_score > -0.2 else "需改进"
                status_color = "#4CAF50" if sentiment_score > 0.2 else "#FFC107" if sentiment_score > -0.2 else "#FF5252"
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">情感健康度</div>
                    <div class="metric-value" style="color: {status_color};">{sentiment_score:.2f}</div>
                    <div style="color: {status_color}; font-size: 0.85rem;">{sentiment_status}</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("---")

            col_pie, col_gauge = st.columns([1, 1])

            with col_pie:
                st.markdown("""
                <div class="card">
                    <div class="card-header">
                        <span class="card-icon">🥧</span>
                        <span class="card-title">情感分布饼图</span>
                    </div>
                """, unsafe_allow_html=True)
                pie_fig = create_sentiment_pie_chart(positive_count, negative_count, neutral_count)
                st.plotly_chart(pie_fig, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with col_gauge:
                st.markdown("""
                <div class="card">
                    <div class="card-header">
                        <span class="card-icon">📊</span>
                        <span class="card-title">整体情感健康度</span>
                    </div>
                """, unsafe_allow_html=True)

                health_score = (sentiment_score + 1) * 50
                gauge_fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=health_score,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 0},
                        'bar': {'color': status_color, 'thickness': 0.3},
                        'bgcolor': 'rgba(30, 30, 46, 0.8)',
                        'borderwidth': 0,
                        'steps': [
                            {'range': [0, 40], 'color': 'rgba(255, 82, 82, 0.3)'},
                            {'range': [40, 60], 'color': 'rgba(255, 193, 7, 0.3)'},
                            {'range': [60, 100], 'color': 'rgba(76, 175, 80, 0.3)'}
                        ],
                        'threshold': {
                            'line': {'color': '#FFFFFF', 'width': 2},
                            'thickness': 0.8,
                            'value': health_score
                        }
                    },
                    title={'text': '情感健康度', 'font': {'color': '#FFFFFF', 'size': 14}},
                    number={'font': {'color': status_color, 'size': 28, 'family': 'Inter'}}
                ))
                gauge_fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    height=220,
                    margin=dict(l=20, r=20, t=50, b=20),
                    font={'family': 'Inter'}
                )
                st.plotly_chart(gauge_fig, use_container_width=True)

                st.markdown(f"""
                <div style="text-align: center; color: #A0A0B0; font-size: 0.85rem;">
                    得分范围: -1(全负面) ~ +1(全正面)<br>
                    当前得分: {sentiment_score:.2f}
                </div>
                """, unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("---")

            category_sentiment = {}
            for r in reviews:
                cat = r['category']
                if cat not in category_sentiment:
                    category_sentiment[cat] = {'positive': 0, 'negative': 0, 'neutral': 0}
                sentiment_key = r['sentiment'].lower()
                if sentiment_key in category_sentiment[cat]:
                    category_sentiment[cat][sentiment_key] += 1

            st.markdown("""
            <div class="card">
                <div class="card-header">
                    <span class="card-icon">📊</span>
                    <span class="card-title">按商品类别的情感分布</span>
                </div>
            """, unsafe_allow_html=True)
            bar_fig = create_category_sentiment_bar(category_sentiment)
            st.plotly_chart(bar_fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("---")

            df = pd.DataFrame(reviews)
            df_display = df[['text', 'category', 'sentiment', 'confidence']].copy()
            df_display.columns = ['评论文本', '商品类别', '情感极性', '置信度']
            df_display['置信度'] = df_display['置信度'].apply(lambda x: f"{x:.1f}%")

            sentiment_colors = {
                'POSITIVE': '#4CAF50',
                'NEGATIVE': '#FF5252',
                'NEUTRAL': '#FFC107'
            }
            df_display['情感极性'] = df_display['情感极性'].apply(
                lambda x: f'<span style="color: {sentiment_colors.get(x, "#A0A0B0")};">{x}</span>'
            )

            st.markdown("""
            <div class="card">
                <div class="card-header">
                    <span class="card-icon">📋</span>
                    <span class="card-title">评论分析结果明细</span>
                </div>
            """, unsafe_allow_html=True)

            st.markdown(df_display.to_html(escape=False, index=False), unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("---")

            st.markdown("""
            <div class="card">
                <div class="card-header">
                    <span class="card-icon">💡</span>
                    <span class="card-title">商业洞察面板</span>
                </div>

                <div class="insight-box">
                    <strong style="color: #4CAF50;">📈 宏观洞察</strong>
                    <p style="color: #A0A0B0; margin-top: 0.5rem;">
                        意见挖掘将单句情感分析扩展到<span class="tooltip">大规模语料<span class="tooltiptext">数万甚至数百万条评论</span></span>，
                        通过统计和可视化揭示用户意见的<span class="tooltip">整体趋势<span class="tooltiptext">正面vs负面占比变化</span></span>和
                        <span class="tooltip">结构化分布<span class="tooltiptext">按产品类别、时间、用户群体等维度分析</span></span>。
                    </p>
                </div>

                <div class="insight-box">
                    <strong style="color: #6C63FF;">📊 情感趋势解读</strong>
                    <p style="color: #A0A0B0; margin-top: 0.5rem;">
                        <ul style="padding-left: 1.5rem;">
                            <li>正面评价占比 > 60%：表示产品<span style="color: #4CAF50;">口碑良好</span></li>
                            <li>正面评价占比 40-60%：表示产品<span style="color: #FFC107;">口碑一般</span>，存在改进空间</li>
                            <li>正面评价占比 < 40%：表示产品<span style="color: #FF5252;">口碑较差</span>，需要紧急优化</li>
                        </ul>
                    </p>
                </div>

                <div class="knowledge-tip">
                    <strong>💡 实际应用场景</strong>
                    <p style="color: #A0A0B0; margin-top: 0.5rem;">
                        <strong>产品改进：</strong>通过属性级情感分析，识别"屏幕差"、"电池不耐用"等产品痛点<br>
                        <strong>危机预警：</strong>当负面评价突然增加时，及时预警并分析原因<br>
                        <strong>竞品分析：</strong>对比不同品牌的情感分布，制定竞争策略<br>
                        <strong>用户反馈：</strong>快速分类和处理海量用户评价，提升运营效率
                    </p>
                </div>
            </div>
            """, unsafe_allow_html=True)


def main():
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0; margin-bottom: 1rem;">
        <h1 class="main-header">🛒 电商评论情感分析与意见挖掘平台</h1>
        <p style="color: #A0A0B0; font-size: 1.1rem;">
            基于Hugging Face轻量级模型 · Plotly交互式可视化 · 深度学习驱动
        </p>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "🧠 知识中心",
        "🎯 基础情感分析",
        "👀 显式vs隐式情感",
        "📊 舆情仪表盘"
    ])

    with tab1:
        render_knowledge_center()

    with tab2:
        render_basic_sentiment_analysis()

    with tab3:
        render_explicit_vs_implicit()

    with tab4:
        render_sentiment_dashboard()

    st.markdown("""
    <footer>
        <p>🛒 电商评论情感分析与意见挖掘平台 | 基于Hugging Face Transformers</p>
        <p style="font-size: 0.8rem; margin-top: 0.5rem;">
            使用模型: lxyuan/distilbert-base-multilingual-cased-sentiments-student
        </p>
    </footer>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
