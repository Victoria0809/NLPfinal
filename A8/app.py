import streamlit as st
import os
import nltk
import jieba
from transformers import MarianMTModel, MarianTokenizer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# ==================== 配置 ====================
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = 'true'

NLTK_DATA_PATH = r"D:\学习\研一下\自然语言处理\A8\nltk_data"
nltk.data.path.insert(0, NLTK_DATA_PATH)

# ==================== 会话状态初始化 ====================
if 'bleu_candidate' not in st.session_state:
    st.session_state['bleu_candidate'] = ""

# ==================== 习语词典 ====================
IDIOMS = {
    "it rains cats and dogs": "倾盆大雨",
    "raining cats and dogs": "下着倾盆大雨",
    "break a leg": "祝你好运",
    "it's a piece of cake": "这很简单",
    "hit the nail on the head": "一针见血",
    "under the weather": "身体不适",
    "spill the beans": "泄露秘密",
    "once in a blue moon": "千载难逢",
}

# ==================== 模型加载 ====================

@st.cache_resource
def load_nmt_model():
    """加载 NMT 模型"""
    try:
        st.info("🔄 正在加载分词器...")
        tokenizer = MarianTokenizer.from_pretrained(
            "./models/opus-mt-en-zh",
            local_files_only=True
        )
        st.success("✅ 分词器加载成功！")

        st.info("🔄 正在加载模型...")
        model = MarianMTModel.from_pretrained(
            "./models/opus-mt-en-zh",
            local_files_only=True
        )
        st.success("✅ 模型加载成功！")

        def translate_with_idioms(text):
            text_lower = text.lower().strip()
            for idiom, translation in IDIOMS.items():
                if idiom in text_lower:
                    return translation
            inputs = tokenizer(text, return_tensors="pt", padding=True)
            translated = model.generate(**inputs)
            return tokenizer.decode(translated[0], skip_special_tokens=True)

        return translate_with_idioms

    except Exception as e:
        st.error(f"❌ 加载失败: {e}")
        return None

# ==================== 规则翻译 ====================

RULE_BASED_DICT = {
    "i": "我", "you": "你", "he": "他", "she": "她", "it": "它",
    "we": "我们", "they": "他们", "is": "是", "am": "是", "are": "是",
    "the": "这", "a": "一个", "an": "一个", "and": "和", "or": "或", 
    "but": "但是", "in": "在", "on": "在", "at": "在", "to": "到",
    "for": "为了", "with": "和", "go": "去", "come": "来", "see": "看",
    "eat": "吃", "like": "喜欢", "love": "爱", "hate": "讨厌", "cat": "猫",
    "dog": "狗", "book": "书", "car": "汽车", "house": "房子", "school": "学校",
    "work": "工作", "good": "好", "bad": "坏", "big": "大", "small": "小",
    "happy": "快乐", "sad": "悲伤", "rains": "下雨", "cats": "猫", "dogs": "狗",
    "rain": "雨", "cat": "猫", "dog": "狗", "today": "今天", "tomorrow": "明天",
    "yesterday": "昨天", "time": "时间", "day": "天", "week": "周", "month": "月",
    "year": "年", "man": "男人", "woman": "女人", "child": "孩子", "people": "人们",
    "this": "这个", "that": "那个", "these": "这些", "those": "那些",
    "my": "我的", "your": "你的", "his": "他的", "her": "她的", "our": "我们的",
    "their": "他们的", "what": "什么", "where": "哪里", "when": "何时", "why": "为什么",
    "how": "如何", "who": "谁", "which": "哪个", "can": "能", "will": "将",
    "would": "会", "should": "应该", "could": "可以", "may": "可能", "might": "也许"
}

def rule_based_translation(text):
    """基于规则的逐词直译"""
    words = text.lower().split()
    translated_words = []
    
    for word in words:
        clean_word = word.strip('.,!?;:')
        translated = RULE_BASED_DICT.get(clean_word, clean_word)
        translated_words.append(translated)
    
    return ' '.join(translated_words)

# ==================== BLEU计算（改进版） ====================

def calculate_bleu_improved(reference, candidate):
    """改进的BLEU计算，支持中文分词"""
    try:
        ref_words = list(jieba.cut(reference.strip()))
        cand_words = list(jieba.cut(candidate.strip()))
        
        if not ref_words:
            ref_words = list(reference.strip())
        if not cand_words:
            cand_words = list(candidate.strip())
        
        smoothie = SmoothingFunction().method4
        score = sentence_bleu(
            [ref_words], 
            cand_words,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoothie
        )
        
        return max(0.0, min(1.0, score))
    
    except Exception as e:
        st.error(f"BLEU计算错误: {e}")
        return 0.0

# ==================== 模块1：NMT翻译 ====================

def nmt_translation_module():
    st.header("🤖 神经机器翻译引擎 (NMT)")
    st.markdown("使用 Helsinki-NLP/opus-mt-en-zh 模型进行英译中翻译")
    
    input_text = st.text_area("请输入英文句子", placeholder="It rains cats and dogs.", height=100)
    
    if st.button("🚀 翻译", key="nmt_translate"):
        if not input_text.strip():
            st.warning("请输入要翻译的英文文本")
        else:
            translator = load_nmt_model()
            if translator:
                with st.spinner("🔄 正在翻译中..."):
                    try:
                        translation = translator(input_text)
                        st.success("✅ 翻译完成！")
                        st.markdown("### 📝 翻译结果：")
                        st.info(translation)
                    except Exception as e:
                        st.error(f"翻译出错: {e}")
            else:
                st.error("模型加载失败")
    
    st.markdown("💡 **观察任务**：尝试输入包含英语俚语或复杂长句的文本。思考：神经机器翻译能否正确处理多义词和上下文语境？")

# ==================== 模块2：规则 vs NMT对比 ====================

def rule_vs_nmt_module():
    st.header("⚖️ 基于规则的直译 vs 神经网络意译")
    
    input_text = st.text_area("请输入英文句子进行对比", placeholder="The cat is on the mat.", height=100, key="compare_input")
    
    if st.button("🔍 对比翻译", key="compare_translate"):
        if not input_text.strip():
            st.warning("请输入要翻译的英文文本")
        else:
            rule_translation = rule_based_translation(input_text)
            
            translator = load_nmt_model()
            if translator:
                try:
                    nmt_translation = translator(input_text)
                except Exception as e:
                    nmt_translation = "NMT翻译失败"
                    st.error(f"NMT翻译出错: {e}")
            else:
                nmt_translation = "NMT模型未加载"
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### 📖 规则翻译（逐词直译）")
                st.warning(rule_translation)
                st.caption("基于词典的逐词替换")
            
            with col2:
                st.markdown("### 🤖 神经翻译（上下文理解）")
                st.success(nmt_translation)
                st.caption("基于深度学习的语境理解")
    
    st.markdown("💡 **观察任务**：对比两种翻译结果。思考：基于规则的翻译在处理语序倒装（如定语从句）、一词多义（如 'pen'）时会遇到怎样不可逾越的鸿沟？")

# ==================== 模块3：BLEU评测 ====================

def bleu_evaluation_module():
    st.header("📊 机器翻译质量自动评测 (BLEU Score)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        source_text = st.text_area("英文原文", 
                                   placeholder="Enter English text here...", 
                                   height=100, 
                                   key="bleu_source")
        reference_translation = st.text_area("人工参考译文", 
                                             placeholder="请输入标准的中文参考译文...", 
                                             height=100, 
                                             key="bleu_reference")
    
    with col2:
        input_method = st.radio("选择输入方式", ["使用NMT翻译", "手动输入"], key="input_method")
        
        if input_method == "使用NMT翻译":
            if st.button("🔄 使用NMT翻译", key="auto_translate"):
                if source_text.strip():
                    translator = load_nmt_model()
                    if translator:
                        try:
                            st.session_state['bleu_candidate'] = translator(source_text)
                            st.success("✅ NMT翻译完成！")
                        except Exception as e:
                            st.error(f"翻译失败: {e}")
                    else:
                        st.error("NMT模型未加载")
                else:
                    st.warning("请输入英文原文")
            
            candidate_translation = st.text_area("NMT生成译文", 
                                                 value=st.session_state.get('bleu_candidate', ''), 
                                                 height=100, 
                                                 key="bleu_candidate_input")
        else:
            candidate_translation = st.text_area("手动输入译文", 
                                                 placeholder="请输入机器生成的候选译文...", 
                                                 height=100, 
                                                 key="manual_candidate")
    
    if st.button("📈 计算BLEU分数", key="calculate_bleu"):
        if not all([source_text.strip(), reference_translation.strip(), candidate_translation.strip()]):
            st.warning("请填写所有输入框")
        else:
            with st.spinner("🔄 计算BLEU分数中..."):
                bleu_score = calculate_bleu_improved(reference_translation, candidate_translation)
            
            st.markdown("### 📊 BLEU评分结果")
            st.progress(bleu_score)
            col1, col2 = st.columns(2)
            with col1:
                st.metric("BLEU分数", f"{bleu_score:.4f}")
            with col2:
                if bleu_score >= 0.7:
                    quality = "🌟 优秀"
                elif bleu_score >= 0.5:
                    quality = "👍 良好"
                elif bleu_score >= 0.3:
                    quality = "⚠️ 一般"
                else:
                    quality = "❌ 较差"
                st.markdown(f"**质量评级：** {quality}")
        
        st.markdown("### 📝 BLEU分数说明")
        st.info("BLEU 分数范围在 0 到 1 之间，越接近 1 表示机器译文与参考译文越相似。它主要通过衡量 n-gram（连续词组）的匹配程度来评估。")
    
    st.markdown("💡 **观察任务**：针对同一句英文，分别提供一个‘词汇完全一样但语序全错’的参考译文，和一个‘语序正确但同义词替换’的参考译文。观察 BLEU 分数的变化，体会 BLEU 算法（基于 n-gram 匹配）在评测翻译质量时的优缺点。")

# ==================== 模块4：核心知识点 ====================

def knowledge_module():
    st.header("🧠 核心知识点")
    
    st.markdown("---")
    st.subheader("📚 机器翻译发展历程")
    st.markdown("机器翻译的研究与发展大体上经历了三次主要浪潮：")
    
    st.markdown("### 1️⃣ 基于规则的机器翻译 (RBMT)")
    st.markdown("假设每种语义在不同语言中有对应符号，通过词典替换和句法规则进行翻译。")
    st.markdown("**技术路线**：直接机器翻译、转换机器翻译、语际机器翻译。")
    st.markdown("**优点**：形态精确、结果可重现。")
    st.markdown("**缺点**：人工编写规则工作量巨大、主观性强、难以保证一致性、无法处理不规范语言、**缺乏上下文信息建模**（例如无法区分 \"The pen is in the box\" 和 \"The box is in the pen\" 中 \"pen\" 的不同含义）。")
    
    st.markdown("### 2️⃣ 基于统计的机器翻译 (SMT)")
    st.markdown("完全从数据驱动，通过对大规模双语语料库的统计来找到表达相同含义的单词或短语。主流方法包括基于词和基于短语的 SMT。")
    
    st.markdown("### 3️⃣ 基于神经网络的机器翻译 (NMT)")
    st.markdown("利用深度神经网络（如 RNN, CNN, Transformer）端到端地学习源语言到目标语言的映射。**能够有效建模长程依赖和上下文信息**，是目前的主流方法。")
    
    st.markdown("---")
    st.subheader("🏗️ 主流 NMT 架构简介")
    
    st.markdown("### RNN-based NMT")
    st.markdown("采用编码器-解码器结构。引入 **注意力机制** 后，性能得到显著提升，因为它允许解码器在生成每个词时关注源句的不同部分。")
    
    st.markdown("### CNN-based NMT (如 ConvS2S)")
    st.markdown("利用卷积层并行处理序列，通过堆叠多层扩大感受野以建模长距离依赖，并引入 **多步注意力机制**。")
    
    st.markdown("### Transformer")
    st.markdown("完全基于 **自注意力机制 (Self-Attention)**，摒弃了循环结构，实现了高度并行化，极大提升了训练和推理效率。其核心组件包括多头注意力、前馈网络、残差连接和层标准化。")
    
    st.markdown("---")
    st.subheader("📊 机器翻译评估方法")
    
    st.markdown("### BLEU (Bilingual Evaluation Understudy)")
    st.markdown("是最常用的自动评估指标。")
    st.markdown("**原理**：衡量机器译文（Candidate）与一个或多个人工参考译文（Reference）之间的 n-gram 匹配程度。")
    st.markdown("**公式要点**：计算修改后的 n-gram 精度的几何平均值，并乘以一个 **短语惩罚因子 (Brevity Penalty, BP)** 来惩罚过短的译文。")
    st.markdown("**取值范围**：0 到 1，分数越高表示译文质量越好。")
    st.markdown("**局限性**：主要关注词汇重合度，对同义词替换不敏感，且无法评估译文的流畅性和语义准确性。")

# ==================== 主应用 ====================

def main():
    st.set_page_config(
        page_title="🤖 机器翻译对比与评测系统",
        page_icon="🌐",
        layout="wide"
    )
    
    st.title("🌐 机器翻译机制对比与评测系统")
    st.markdown("Week 9 随堂 Vibe 实验：机器翻译机制与质量评测系统")
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "🤖 神经机器翻译",
        "⚖️ 规则 vs 神经对比", 
        "📊 BLEU质量评测",
        "🧠 核心知识点"
    ])
    
    with tab1:
        nmt_translation_module()
    
    with tab2:
        rule_vs_nmt_module()
    
    with tab3:
        bleu_evaluation_module()
    
    with tab4:
        knowledge_module()

if __name__ == "__main__":
    main()
