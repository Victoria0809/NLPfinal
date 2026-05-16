import streamlit as st
import json
import pandas as pd
import re
import streamlit.components.v1 as components

st.set_page_config(
    page_title="信息抽取与知识图谱构建系统",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .stApp {
        background-color: #1a1a2e;
        color: #e6e6e6;
    }
    .main-header {
        font-family: 'Helvetica Neue', Arial, sans-serif;
        font-size: 32px;
        font-weight: bold;
        color: #4CC9F0;
        margin-bottom: 20px;
    }
    .card {
        background-color: #252542;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 24px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .knowledge-card {
        background-color: #252542;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 16px;
    }
    .highlight-PERSON {
        background-color: rgba(76, 201, 240, 0.3);
        padding: 2px 6px;
        border-radius: 4px;
        border: 1px solid #4CC9F0;
    }
    .highlight-ORGANIZATION {
        background-color: rgba(114, 239, 221, 0.3);
        padding: 2px 6px;
        border-radius: 4px;
        border: 1px solid #72EFDD;
    }
    .highlight-LOCATION {
        background-color: rgba(157, 78, 221, 0.3);
        padding: 2px 6px;
        border-radius: 4px;
        border: 1px solid #9D4EDD;
    }
    .highlight-EVENT {
        background-color: rgba(249, 199, 79, 0.3);
        padding: 2px 6px;
        border-radius: 4px;
        border: 1px solid #F9C74F;
    }
    .bio-tag {
        font-family: 'Consolas', monospace;
        font-size: 12px;
        color: #888;
        margin-top: 4px;
    }
    .token-container {
        display: inline-block;
        text-align: center;
        margin: 4px;
        padding: 4px 8px;
        background-color: #2d2d44;
        border-radius: 4px;
    }
    .token-text {
        font-weight: bold;
    }
    .relation-table {
        width: 100%;
    }
    .stButton button {
        background-color: #4CC9F0;
        color: #1a1a2e;
        font-weight: bold;
        border-radius: 8px;
        border: none;
        padding: 10px 20px;
    }
    .stButton button:hover {
        background-color: #3ba8c9;
    }
    .tip-box {
        background-color: #2d2d44;
        border-left: 4px solid #F9C74F;
        padding: 12px 16px;
        margin-top: 16px;
        border-radius: 4px;
    }
    .learning-tip {
        font-style: italic;
        color: #F9C74F;
        margin-top: 12px;
        padding-top: 12px;
        border-top: 1px solid #3a3a5c;
    }
    </style>
""", unsafe_allow_html=True)

ENTITY_COLORS = {
    "PERSON": "#4CC9F0",
    "ORGANIZATION": "#72EFDD",
    "LOCATION": "#9D4EDD",
    "EVENT": "#F9C74F"
}

ENTITY_SHAPES = {
    "PERSON": "circle",
    "ORGANIZATION": "rect",
    "LOCATION": "diamond",
    "EVENT": "triangle"
}

def simple_ner_rule_based(text):
    """基于简单规则的NER提取 - 完全根据用户输入动态提取"""
    entities = []

    name_before_keywords = ['的创始人', '创立', '创办', '创建', '成立', 'CEO', '董事长', '总裁', '总经理', '教授', '老师', '医生', '律师']
    for keyword in name_before_keywords:
        if keyword in text:
            idx = text.find(keyword)
            start = max(0, idx - 4)
            potential_name = text[start:idx].strip()
            if len(potential_name) >= 2 and len(potential_name) <= 6:
                potential_name = potential_name.strip('，,、的')
                if potential_name and not any(c.isdigit() for c in potential_name):
                    if potential_name not in [e['text'] for e in entities]:
                        entities.append({
                            "text": potential_name,
                            "type": "PERSON",
                            "start": text.find(potential_name),
                            "end": text.find(potential_name) + len(potential_name)
                        })

    english_names = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*', text)
    for name in english_names:
        if len(name.split()) <= 3 and name not in [e['text'] for e in entities]:
            if not any(org in name for org in ['Company', 'University', 'College', 'Inc', 'Corp', 'Ltd', 'Group']):
                entities.append({
                    "text": name,
                    "type": "PERSON",
                    "start": text.find(name),
                    "end": text.find(name) + len(name)
                })

    chinese_org_keywords = ['公司', '集团', '大学', '学院', '医院', '银行', '研究所', '研究院', '机构', '协会', '医院', '酒店', '餐厅']
    for keyword in chinese_org_keywords:
        pattern = f'([\u4e00-\u9fa5]{{2,15}}{keyword})'
        matches = re.findall(pattern, text)
        for match in matches:
            if match not in [e['text'] for e in entities]:
                entities.append({
                    "text": match,
                    "type": "ORGANIZATION",
                    "start": text.find(match),
                    "end": text.find(match) + len(match)
                })

    english_org_patterns = [
        r'\b([A-Z][a-z]*(?:\s+[A-Z][a-z]*)*\s+(?:Inc|Corp|Ltd|LLC|Co|Company|Group|University|College))\b',
        r'\b(Google|Apple|Microsoft|Amazon|Facebook|Tesla|LinkedIn|Intel|IBM|Oracle|Adobe)\b'
    ]
    for pattern in english_org_patterns:
        matches = re.findall(pattern, text)
        for match in matches:
            if match not in [e['text'] for e in entities]:
                entities.append({
                    "text": match,
                    "type": "ORGANIZATION",
                    "start": text.find(match),
                    "end": text.find(match) + len(match)
                })

    location_keywords = ['位于', '在', '坐落于', '的总部在', '来自']
    for keyword in location_keywords:
        if keyword in text:
            idx = text.find(keyword)
            remaining = text[idx:]
            location_pattern = r'([\u4e00-\u9fa5]{2,10}(?:省|市|区|县|镇|村|州|国|街|路))'
            matches = re.findall(location_pattern, remaining)
            for match in matches:
                if match not in [e['text'] for e in entities]:
                    entities.append({
                        "text": match,
                        "type": "LOCATION",
                        "start": remaining.find(match) + idx,
                        "end": remaining.find(match) + idx + len(match)
                    })

            english_loc_pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]*)*(?:State|City|Country|County|Province|District))\b'
            matches = re.findall(english_loc_pattern, remaining)
            for match in matches:
                if match not in [e['text'] for e in entities]:
                    entities.append({
                        "text": match,
                        "type": "LOCATION",
                        "start": remaining.find(match) + idx,
                        "end": remaining.find(match) + idx + len(match)
                    })

    unique_entities = []
    seen = set()
    for ent in entities:
        if ent['text'] not in seen:
            seen.add(ent['text'])
            unique_entities.append(ent)

    return unique_entities

def simple_re_rule_based(text, entities):
    """基于简单规则的关系抽取 - 完全根据用户输入动态提取"""
    relations = []

    if not entities:
        return relations

    founder_patterns = [
        (r'([\u4e00-\u9fa5A-Za-z\s]{2,10})创立了?([\u4e00-\u9fa5A-Za-z\s公司集团]+)', 'FOUNDER_OF'),
        (r'([\u4e00-\u9fa5A-Za-z\s]{2,10})创办了?([\u4e00-\u9fa5A-Za-z\s公司集团]+)', 'FOUNDER_OF'),
        (r'([\u4e00-\u9fa5A-Za-z\s]{2,10})创建了?([\u4e00-\u9fa5A-Za-z\s公司集团]+)', 'FOUNDER_OF'),
        (r'([\u4e00-\u9fa5A-Za-z\s]{2,10})成立?([\u4e00-\u9fa5A-Za-z\s公司集团]+)', 'FOUNDER_OF'),
    ]

    for pattern, rel_type in founder_patterns:
        matches = re.findall(pattern, text)
        for match in matches:
            if len(match) == 2:
                source = match[0].strip()
                target = match[1].strip()
                if any(e['text'] == source or source in e['text'] for e in entities):
                    if any(e['text'] == target or target in e['text'] for e in entities):
                        if not any(r['source'] == source and r['target'] == target for r in relations):
                            relations.append({"source": source, "target": target, "relation": rel_type})

    ceo_patterns = [
        (r'([\u4e00-\u9fa5A-Za-z\s]{2,10})，?(?:CEO|首席执行官|总裁|董事长|总经理)是?([\u4e00-\u9fa5A-Za-z\s公司集团]+)', 'CEO_OF'),
        (r'([\u4e00-\u9fa5A-Za-z\s]{2,10})是([\u4e00-\u9fa5A-Za-z\s公司集团]+)(?:的|的)(?:CEO|首席执行官|总裁|董事长)', 'CEO_OF'),
        (r'([\u4e00-\u9fa5A-Za-z\s]{2,10}),?\s*(?:CEO|CEO of|Chairman of)\s*([A-Za-z\s\.]+)', 'CEO_OF'),
    ]

    for pattern, rel_type in ceo_patterns:
        matches = re.findall(pattern, text)
        for match in matches:
            if len(match) == 2:
                source = match[0].strip()
                target = match[1].strip()
                if any(e['text'] == source or source in e['text'] for e in entities):
                    if any(e['text'] == target or target in e['text'] for e in entities):
                        if not any(r['source'] == source and r['target'] == target for r in relations):
                            relations.append({"source": source, "target": target, "relation": rel_type})

    location_patterns = [
        (r'([\u4e00-\u9fa5A-Za-z\s]{2,15})(?:位于|坐落于|总部位于|总部在)([\u4e00-\u9fa5A-Za-z\s]+?)(?:省|市|区|县)', 'LOCATED_IN'),
        (r'([\u4e00-\u9fa5A-Za-z\s]{2,15})\s+(?:is located in|is based in|headquartered in)\s+([A-Za-z\s]+)', 'LOCATED_IN'),
    ]

    for pattern, rel_type in location_patterns:
        matches = re.findall(pattern, text)
        for match in matches:
            if len(match) == 2:
                source = match[0].strip()
                target = match[1].strip()
                if any(e['text'] == source or source in e['text'] for e in entities if e['type'] in ['PERSON', 'ORGANIZATION']):
                    if any(e['text'] == target or target in e['text'] for e in entities if e['type'] == 'LOCATION'):
                        if not any(r['source'] == source and r['target'] == target for r in relations):
                            relations.append({"source": source, "target": target, "relation": rel_type})

    return relations

def process_text(text):
    """根据用户输入动态处理文本"""
    if not text or not text.strip():
        return None, None

    entities = simple_ner_rule_based(text)
    relations = simple_re_rule_based(text, entities)

    tokens = re.findall(r'[\u4e00-\u9fa5]+|[A-Za-z]+', text)
    bio_tags = []

    for token in tokens:
        found = False
        for ent in entities:
            if ent['text'] == token or token in ent['text']:
                if token == ent['text'].split()[0]:
                    prefix = 'B-'
                else:
                    prefix = 'I-'
                bio_tags.append(f"{prefix}{ent['type'][:3].upper()}")
                found = True
                break
        if not found:
            bio_tags.append('O')

    return {
        "entities": entities,
        "bio_tags": bio_tags,
        "tokens": tokens
    }, relations

def highlight_entities(text, entities):
    result = []
    last_end = 0
    entities_sorted = sorted(entities, key=lambda x: x["start"])
    for ent in entities_sorted:
        if ent["start"] > last_end:
            result.append(text[last_end:ent["start"]])
        highlight_class = f"highlight-{ent['type']}"
        result.append(f'<span class="{highlight_class}" title="{ent["type"]}">{ent["text"]}</span>')
        last_end = ent["end"]
    if last_end < len(text):
        result.append(text[last_end:])
    return "".join(result)

def render_bio_tags(tokens, bio_tags):
    html = "<div>"
    for token, tag in zip(tokens, bio_tags):
        html += f'<div class="token-container"><div class="token-text">{token}</div><div class="bio-tag">{tag}</div></div>'
    html += "</div>"
    return html

def convert_to_graph_data(entities, relations):
    node_map = {}
    nodes = []
    node_id = 1

    for ent in entities:
        if ent["text"] not in node_map:
            nodes.append({
                "id": node_id,
                "name": ent["text"],
                "type": ent["type"],
                "symbolSize": 25 if ent["type"] == "PERSON" else 30 if ent["type"] == "ORGANIZATION" else 20,
                "itemStyle": {"color": ENTITY_COLORS.get(ent["type"], "#fff")}
            })
            node_map[ent["text"]] = node_id
            node_id += 1

    edges = []
    for rel in relations:
        for ent in entities:
            if rel["source"] in ent["text"] or ent["text"] in rel["source"]:
                source_id = node_map.get(ent["text"])
                break
        else:
            source_id = None

        for ent in entities:
            if rel["target"] in ent["text"] or ent["text"] in rel["target"]:
                target_id = node_map.get(ent["text"])
                break
        else:
            target_id = None

        if source_id and target_id and source_id != target_id:
            edges.append({
                "source": source_id,
                "target": target_id,
                "name": rel["relation"],
                "lineStyle": {"width": 2, "color": "#FF6B6B"},
                "label": {"show": True, "color": "#FF6B6B", "fontSize": 10}
            })

    return {"nodes": nodes, "edges": edges}

def render_echarts_graph(graph_data, show_labels=True, height="600px"):
    """使用 ECharts 渲染知识图谱"""
    nodes = graph_data["nodes"]
    edges = graph_data["edges"]

    option = {
        "backgroundColor": "#1a1a2e",
        "tooltip": {"formatter": "{b}"},
        "legend": {"data": ["PERSON", "ORGANIZATION", "LOCATION"], "textStyle": {"color": "#e6e6e6"}},
        "series": [
            {
                "name": "知识图谱",
                "type": "graph",
                "layout": "force",
                "data": nodes,
                "links": edges,
                "roam": True,
                "label": {"show": True, "position": "right", "formatter": "{b}", "color": "#e6e6e6"},
                "lineStyle": {"color": "source", "curveness": 0.3},
                "force": {"repulsion": 400, "gravity": 0.1, "edgeLength": 150}
            }
        ]
    }

    html_content = f"""
    <div id="graph-container" style="width:100%; height:{height};"></div>
    <script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
    <script>
        var myChart = echarts.init(document.getElementById('graph-container'));
        var option = {json.dumps(option, ensure_ascii=False)};
        myChart.setOption(option);

        window.addEventListener('resize', function() {{
            myChart.resize();
        }});
    </script>
    """

    components.html(html_content, height=int(height.replace("px", "")))

def init_session_state():
    """在创建任何UI元素前初始化所有session_state变量"""
    if 'input_text' not in st.session_state:
        st.session_state.input_text = ""
    if 'ner_results' not in st.session_state:
        st.session_state.ner_results = None
    if 'relations' not in st.session_state:
        st.session_state.relations = None
    if 'last_processed_text' not in st.session_state:
        st.session_state.last_processed_text = ""
    if 'show_bio' not in st.session_state:
        st.session_state.show_bio = False
    if 'node_size_scale' not in st.session_state:
        st.session_state.node_size_scale = 1.0
    if 'show_edge_labels' not in st.session_state:
        st.session_state.show_edge_labels = True
    if 'show_analysis' not in st.session_state:
        st.session_state.show_analysis = False

def render_knowledge_sidebar():
    """渲染右侧知识点总结面板"""
    st.markdown('<div class="card"><h3>📚 知识点总结</h3></div>', unsafe_allow_html=True)

    with st.expander("🔍 命名实体识别 (NER)", expanded=False):
        st.markdown("""
        <div class="knowledge-card">
            <h4>命名实体识别核心概念</h4>
            <ul>
                <li><b>定义</b>：从非结构化文本中识别具有特定意义的实体</li>
                <li><b>两大类型</b>：非嵌套实体、嵌套实体</li>
                <li><b>BIO标注体系</b>：B-X（开始）、I-X（中间）、O（非实体）</li>
                <li><b>主要挑战</b>：歧义问题、未登录词</li>
                <li><b>先进方法</b>：TENER模型、Lattice LSTM、Span-based方法</li>
            </ul>
            <div class="learning-tip">💡 学习提示：BIO标注帮助模型精确确定实体边界</div>
        </div>
        """, unsafe_allow_html=True)

    with st.expander("🔗 实体关系抽取 (RE)", expanded=False):
        st.markdown("""
        <div class="knowledge-card">
            <h4>关系抽取核心概念</h4>
            <ul>
                <li><b>定义</b>：识别实体之间的语义关系，用三元组&lt;HEAD, RELATION, TAIL&gt;表示</li>
                <li><b>主要分类</b>：预定义关系抽取、开放关系抽取</li>
                <li><b>抽取方法</b>：流水线式、联合式</li>
                <li><b>监督学习</b>：有监督、远程监督</li>
                <li><b>先进模型</b>：PCNN+Attention、Graph Convolutional Networks、OpenIE</li>
            </ul>
            <div class="learning-tip">💡 学习提示：关系抽取的本质是在图结构中为实体节点之间预测特定语义类型的边</div>
        </div>
        """, unsafe_allow_html=True)

    with st.expander("🌐 知识图谱可视化", expanded=False):
        st.markdown("""
        <div class="knowledge-card">
            <h4>知识图谱与可视化</h4>
            <ul>
                <li><b>知识图谱构建</b>：节点（实体）、边（关系）、属性</li>
                <li><b>信息抽取作用</b>：将非结构化文本转换为结构化数据</li>
                <li><b>可视化挑战</b>：布局算法、交互设计、视觉编码</li>
                <li><b>应用场景</b>：智能搜索、数据分析、决策支持</li>
            </ul>
            <div class="learning-tip">💡 学习提示：知识图谱将"线性文本"转化为"网状结构数据"</div>
        </div>
        """, unsafe_allow_html=True)

def render_ner_tab():
    """渲染命名实体识别标签页"""
    st.markdown('<div class="card"><h3>📍 命名实体识别与BIO标注</h3></div>', unsafe_allow_html=True)

    input_text_widget = st.text_area(
        "输入文本",
        value=st.session_state.input_text,
        key="input_text_widget",
        height=150,
        placeholder="请输入要分析的文本，例如：马云创立了阿里巴巴..."
    )

    if input_text_widget != st.session_state.input_text:
        st.session_state.input_text = input_text_widget
        if input_text_widget.strip():
            with st.spinner("正在分析文本..."):
                ner_results, relations = process_text(input_text_widget)
                st.session_state.ner_results = ner_results
                st.session_state.relations = relations
                st.session_state.last_processed_text = input_text_widget
                if ner_results and ner_results['entities']:
                    st.success(f"✓ 分析完成！识别出 {len(ner_results['entities'])} 个实体，{len(relations) if relations else 0} 个关系")
                else:
                    st.warning("未识别到实体，请尝试其他文本")
        else:
            st.session_state.ner_results = None
            st.session_state.relations = None
            st.session_state.last_processed_text = ""

    if st.button("🔍 开始抽取", type="primary", use_container_width=True, key="ner_btn"):
        if input_text_widget.strip():
            with st.spinner("正在分析文本..."):
                ner_results, relations = process_text(input_text_widget)
                st.session_state.ner_results = ner_results
                st.session_state.relations = relations
                st.session_state.last_processed_text = input_text_widget
                if ner_results and ner_results['entities']:
                    st.success(f"✓ 分析完成！识别出 {len(ner_results['entities'])} 个实体，{len(relations) if relations else 0} 个关系")
                else:
                    st.warning("未识别到实体，请尝试其他文本")
                st.rerun()
        else:
            st.warning("请输入要分析的文本")

    if st.session_state.ner_results and st.session_state.ner_results.get('entities'):
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("抽取结果")

        show_bio_widget = st.checkbox(
            "显示BIO标注",
            value=st.session_state.show_bio,
            key="bio_toggle_widget"
        )

        if show_bio_widget != st.session_state.show_bio:
            st.session_state.show_bio = show_bio_widget

        if st.session_state.show_bio:
            st.markdown(render_bio_tags(
                st.session_state.ner_results["tokens"],
                st.session_state.ner_results["bio_tags"]
            ), unsafe_allow_html=True)
        else:
            highlighted_text = highlight_entities(
                st.session_state.input_text,
                st.session_state.ner_results["entities"]
            )
            st.markdown(f"<p style='font-size: 16px; line-height: 1.8;'>{highlighted_text}</p>", unsafe_allow_html=True)

        st.subheader("实体列表")
        entities_df = pd.DataFrame(st.session_state.ner_results["entities"])
        st.dataframe(entities_df, width='stretch')

        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="tip-box">
            <b>🔍 观察任务：</b><br>
            尝试输入其他句子，如"马云创立了阿里巴巴"或"University of California, Los Angeles was founded in 1919"<br>
            <b>思考问题</b>：系统如何根据不同文本识别不同实体？
        </div>
        """, unsafe_allow_html=True)
    elif st.session_state.input_text.strip():
        st.info("点击上方按钮开始分析，或直接输入文本自动分析")

def render_relations_tab():
    """渲染关系抽取标签页"""
    st.markdown('<div class="card"><h3>📍 实体关系抽取</h3></div>', unsafe_allow_html=True)

    if st.session_state.relations and len(st.session_state.relations) > 0:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("关系三元组")

        relations_df = pd.DataFrame(st.session_state.relations)
        if not relations_df.empty:
            relations_df.columns = ["主体(Subject)", "客体(Object)", "关系(Predicate)"]
            relations_df = relations_df[["主体(Subject)", "关系(Predicate)", "客体(Object)"]]
            st.dataframe(relations_df, width='stretch')

        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="tip-box">
            <b>🔍 观察任务：</b><br>
            检查关系抽取是否正确反映了文本中的语义关联
        </div>
        """, unsafe_allow_html=True)
    else:
        if st.session_state.ner_results and st.session_state.ner_results.get('entities'):
            st.info("未从文本中识别到关系，请尝试包含「创始人」「位于」等词语的文本")
        else:
            st.info("请先在第一个模块输入文本并运行抽取")

def render_graph_tab():
    """渲染知识图谱标签页"""
    st.markdown('<div class="card"><h3>📍 知识图谱交互可视化</h3></div>', unsafe_allow_html=True)

    if st.session_state.ner_results and st.session_state.ner_results.get('entities'):
        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1, 1, 1])

        with col_ctrl1:
            if st.button("🔄 重置布局", key="reset_layout_widget"):
                st.rerun()

        with col_ctrl2:
            node_size_widget = st.slider(
                "节点大小", 0.5, 2.0,
                st.session_state.node_size_scale, 0.1,
                key="node_size_widget"
            )
            if node_size_widget != st.session_state.node_size_scale:
                st.session_state.node_size_scale = node_size_widget

        with col_ctrl3:
            show_edge_widget = st.checkbox(
                "显示关系标签",
                value=st.session_state.show_edge_labels,
                key="show_edge_widget"
            )
            if show_edge_widget != st.session_state.show_edge_labels:
                st.session_state.show_edge_labels = show_edge_widget

        graph_data = convert_to_graph_data(
            st.session_state.ner_results["entities"],
            st.session_state.relations if st.session_state.relations else []
        )

        for node in graph_data["nodes"]:
            node["symbolSize"] = node["symbolSize"] * st.session_state.node_size_scale

        for edge in graph_data["edges"]:
            edge["label"]["show"] = st.session_state.show_edge_labels

        render_echarts_graph(graph_data, show_labels=st.session_state.show_edge_labels, height="600px")

        st.markdown("""
        <div class="tip-box">
            <b>🔍 交互提示：</b><br>
            • 鼠标拖拽节点可调整位置<br>
            • 滚轮可缩放图谱<br>
            • 点击节点可查看详情
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("请先在第一个模块输入文本并运行抽取")

def render_analysis_tab():
    """渲染综合分析标签页"""
    st.markdown('<div class="card"><h3>📍 综合分析与导出</h3></div>', unsafe_allow_html=True)

    if st.session_state.ner_results and st.session_state.ner_results.get('entities'):
        if st.button("📊 生成分析报告", key="generate_report_widget"):
            st.session_state.show_analysis = True
            st.rerun()

        if st.session_state.show_analysis:
            entities = st.session_state.ner_results["entities"]
            relations = st.session_state.relations if st.session_state.relations else []

            entity_count = len(entities)
            relation_count = len(relations)

            type_count = {}
            for ent in entities:
                etype = ent["type"]
                type_count[etype] = type_count.get(etype, 0) + 1

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("📈 分析报告")

            col_stat1, col_stat2, col_stat3 = st.columns(3)
            col_stat1.metric("实体总数", entity_count)
            col_stat2.metric("关系总数", relation_count)
            col_stat3.metric("实体类型数", len(type_count))

            if type_count:
                st.subheader("实体类型分布")
                type_df = pd.DataFrame(list(type_count.items()), columns=["实体类型", "数量"])
                st.bar_chart(type_df.set_index("实体类型"))

            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📥 导出结果")

        export_col1, export_col2, export_col3 = st.columns(3)

        with export_col1:
            if st.button("导出 JSON", key="export_json_widget"):
                export_data = {
                    "original_text": st.session_state.input_text,
                    "entities": st.session_state.ner_results["entities"],
                    "relations": st.session_state.relations if st.session_state.relations else []
                }
                json_str = json.dumps(export_data, ensure_ascii=False, indent=2)
                st.download_button(
                    label="⬇️ 下载 JSON",
                    data=json_str,
                    file_name="ie_results.json",
                    mime="application/json"
                )

        with export_col2:
            if st.button("导出 CSV", key="export_csv_widget"):
                entities_df = pd.DataFrame(st.session_state.ner_results["entities"])
                st.download_button(
                    label="⬇️ 下载实体CSV",
                    data=entities_df.to_csv(index=False, encoding='utf-8-sig'),
                    file_name="entities.csv",
                    mime="text/csv"
                )
                if st.session_state.relations:
                    relations_df = pd.DataFrame(st.session_state.relations)
                    st.download_button(
                        label="⬇️ 下载关系CSV",
                        data=relations_df.to_csv(index=False, encoding='utf-8-sig'),
                        file_name="relations.csv",
                        mime="text/csv"
                    )

        with export_col3:
            if st.button("🗑️ 清空", key="clear_data_widget"):
                st.session_state.input_text = ""
                st.session_state.ner_results = None
                st.session_state.relations = None
                st.session_state.show_analysis = False
                st.session_state.last_processed_text = ""
                st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("请先在第一个模块输入文本并运行抽取")

def render_ui():
    """渲染UI界面"""
    st.markdown('<div class="main-header">🌐 信息抽取与知识图谱构建系统</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])

    with col2:
        render_knowledge_sidebar()

    with col1:
        tab1, tab2, tab3, tab4 = st.tabs(["🔍 命名实体识别", "🔗 关系抽取", "🌐 知识图谱", "📊 综合分析"])

        with tab1:
            render_ner_tab()

        with tab2:
            render_relations_tab()

        with tab3:
            render_graph_tab()

        with tab4:
            render_analysis_tab()

def main():
    init_session_state()
    render_ui()

if __name__ == "__main__":
    main()
