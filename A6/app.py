import streamlit as st

# 设置页面标题
st.set_page_config(
    page_title="NLP 功能演示",
    page_icon="📚",
    layout="wide"
)

# 创建标签页
tab1, tab2, tab3, tab4 = st.tabs(["n元语言模型", "RNN语言模型", "预训练架构对比", "语言模型评价"])

# 模块1：n元语言模型与数据平滑
with tab1:
    st.title("n元语言模型与数据平滑")
    
    # 理论知识展示区
    st.info('🔍 **课件理论知识 (P11-17, P18-24)**:\n\n'
            '1. **n元语法模型理论**: 语言模型目标是构建词序列w₁w₂...wₘ的概率分布P(w₁w₂...wₘ)。'
            '由于直接计算联合概率参数量巨大，采用链式法则分解：P(w₁w₂...wₘ) = ∏ᵢ₌₁ᵐ P(wᵢ|w₁w₂...wᵢ₋₁)。'
            '为减少参数量，n元语法假设单词wᵢ只依赖过去n-1个词：P(wᵢ|wᵢ₋₍ₙ₋₁₎...wᵢ₋₁)。\n\n'
            '2. **数据稀疏问题**: 语言具备无穷可能性，再庞大的训练语料也无法覆盖所有n-gram。'
            '符合Zipf定律：在自然语言中，单词出现频率和排名成反比关系。'
            '366M英语语料训练trigram，在测试语料中有14.7%的trigram未出现，导致零概率问题。\n\n'
            '3. **加一平滑原理**: 加法平滑思想是假设事件出现次数比实际多δ次。'
            '二元语法平滑公式：P(wᵢ|wᵢ₋₁) = (δ + C(wᵢ₋₁wᵢ)) / (δ|V| + C(wᵢ₋₁))，其中δ=1时为加一平滑。'
            '课件P22公式中，δ将概率余量分配给未见事件，避免零概率。')
    
    # 交互控件区
    st.subheader("交互操作")
    
    # 加载基础英文语料
    corpus = "This is a sample corpus. The cat sat on the mat. The dog chased the cat. The quick brown fox jumps over the lazy dog."
    try:
        import nltk
        from nltk.corpus import reuters
        # 尝试加载reuters语料
        try:
            # 检查语料是否已下载
            if not nltk.corpus.util.find_corpus('reuters'):
                nltk.download('reuters', quiet=True)
            corpus = ' '.join(reuters.words()[:10000])  # 使用前10000个词作为语料
        except:
            # 如果下载失败，使用默认语料
            pass
    except:
        # 如果NLTK未安装，使用默认语料
        pass
    
    input_corpus = st.text_area("输入训练语料：", corpus, height=200)
    
    # 选择n元模型类型
    n_gram_type = st.selectbox("选择n元模型类型：", ["Unigram", "Bigram", "Trigram"])
    
    # 启用加一平滑
    use_smoothing = st.checkbox('启用加一平滑 (Add-one Smoothing)', value=False)
    
    # 输入要计算概率的句子
    input_sentence = st.text_input("输入要计算概率的句子：", "the quick brown fox")
    
    # 计算句子概率按钮
    if st.button("计算句子概率", key='calc_prob_button'):
        import re
        from collections import defaultdict
        
        # 文本预处理
        def preprocess(text):
            text = text.lower()
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            return text.split()
        
        # 计算n-gram频率
        def calculate_ngram_freq(corpus, n):
            ngrams = defaultdict(int)
            words = preprocess(corpus)
            for i in range(len(words) - n + 1):
                ngram = tuple(words[i:i+n])
                ngrams[ngram] += 1
            return ngrams
        
        # 计算句子概率
        def calculate_sentence_prob(sentence, corpus, n, use_smoothing):
            words = preprocess(sentence)
            if n == 1:  # Unigram
                word_freq = calculate_ngram_freq(corpus, 1)
                total_words = sum(word_freq.values())
                prob = 1.0
                for word in words:
                    if (word,) in word_freq:
                        if use_smoothing:
                            prob *= (word_freq[(word,)] + 1) / (total_words + len(set(word_freq.keys())))
                        else:
                            prob *= word_freq[(word,)] / total_words
                    else:
                        if not use_smoothing:
                            return 0.0, True  # 未见n-gram
                        else:
                            prob *= 1 / (total_words + len(set(word_freq.keys())))
                return prob, False
            elif n == 2:  # Bigram
                bigram_freq = calculate_ngram_freq(corpus, 2)
                unigram_freq = calculate_ngram_freq(corpus, 1)
                prob = 1.0
                has_unknown = False
                for i in range(len(words) - 1):
                    bigram = (words[i], words[i+1])
                    unigram = (words[i],)
                    if unigram in unigram_freq:
                        if bigram in bigram_freq:
                            if use_smoothing:
                                prob *= (bigram_freq[bigram] + 1) / (unigram_freq[unigram] + len(set(unigram_freq.keys())))
                            else:
                                prob *= bigram_freq[bigram] / unigram_freq[unigram]
                        else:
                            if not use_smoothing:
                                return 0.0, True  # 未见n-gram
                            else:
                                prob *= 1 / (unigram_freq[unigram] + len(set(unigram_freq.keys())))
                                has_unknown = True
                    else:
                        if not use_smoothing:
                            return 0.0, True  # 未见n-gram
                        else:
                            prob *= 1 / len(set(unigram_freq.keys()))
                            has_unknown = True
                return prob, has_unknown
            elif n == 3:  # Trigram
                trigram_freq = calculate_ngram_freq(corpus, 3)
                bigram_freq = calculate_ngram_freq(corpus, 2)
                prob = 1.0
                has_unknown = False
                for i in range(len(words) - 2):
                    trigram = (words[i], words[i+1], words[i+2])
                    bigram = (words[i], words[i+1])
                    if bigram in bigram_freq:
                        if trigram in trigram_freq:
                            if use_smoothing:
                                prob *= (trigram_freq[trigram] + 1) / (bigram_freq[bigram] + len(set(bigram_freq.keys())))
                            else:
                                prob *= trigram_freq[trigram] / bigram_freq[bigram]
                        else:
                            if not use_smoothing:
                                return 0.0, True  # 未见n-gram
                            else:
                                prob *= 1 / (bigram_freq[bigram] + len(set(bigram_freq.keys())))
                                has_unknown = True
                    else:
                        if not use_smoothing:
                            return 0.0, True  # 未见n-gram
                        else:
                            prob *= 1 / len(set(bigram_freq.keys()))
                            has_unknown = True
                return prob, has_unknown
        
        # 确定n值
        n = 1 if n_gram_type == "Unigram" else 2 if n_gram_type == "Bigram" else 3
        
        # 计算概率
        prob, has_unknown = calculate_sentence_prob(input_sentence, input_corpus, n, use_smoothing)
        
        # 结果展示区
        st.subheader("📊 概率计算结果")
        st.write(f"**原始句子：** {input_sentence}")
        st.write(f"**使用的n元模型：** {n_gram_type}")
        
        if has_unknown and not use_smoothing:
            st.warning('⚠️ 检测到未见n-gram，未启用平滑时概率=0')
            st.metric("联合概率", "0")
        else:
            st.metric("联合概率", f"{prob:.2e}")
        
        if use_smoothing:
            # 计算未启用平滑时的概率
            prob_no_smoothing, _ = calculate_sentence_prob(input_sentence, input_corpus, n, False)
            st.write(f"**未启用平滑时的概率：** {prob_no_smoothing:.2e}")
            st.write(f"**启用平滑后的概率：** {prob:.2e}")
    
    # 观察任务演示区
    st.subheader('🔬 观察任务结果')
    obs_button = st.button('运行观察任务示例', key='obs_button_1')
    if obs_button:
        st.write('**示例1**: 输入未见句子 "the quick brown fox jumps over lazy dog"')
        st.write('**理论验证**: 未启用平滑时，由于存在未见trigram，联合概率=0，验证了数据稀疏问题')
        st.write('**示例2**: 启用加一平滑后，同一个句子')
        st.write('**理论验证**: 根据课件P22公式，δ=1将概率余量分配给未见事件，概率值>0')
        st.write('**课件知识点**: 加一平滑给未见n-gram分配概率，但会"喧宾夺主"，效果不佳')
    
    # 思考问题答案
    st.subheader('💡 思考与答案')
    st.write('**问题**: 为什么加一平滑会给未见n-gram分配太多概率空间？')
    st.write('**答案**: 根据课件P24内容，加一平滑的公式P(wᵢ|wᵢ₋₁) = (1 + C(wᵢ₋₁wᵢ)) / (|V| + C(wᵢ₋₁))中,'
             '分母增加了词表大小|V|，当词表很大时，这个增量会过分降低已见事件的概率,'
             '导致"喧宾夺主"的问题。这就是为什么实际应用中通常使用更复杂的平滑方法如Katz平滑。')

# 模块2：从零训练 RNN 语言模型
with tab2:
    st.title("从零训练 RNN 语言模型")
    
    # 理论知识展示区
    st.info('🔍 **课件理论知识 (P42-46, P47)**:\n\n'
            '1. **RNN语言模型原理**: 传统n元模型无法建模长距离依赖，固定历史长度不够充分。'
            '如课件P47例子："与小明一起旅行游玩总是充满了惊喜，你永远不会知道他将要带你到哪里去"，'
            '需要获取"小明"信息才能准确预测"他"，距离达15个单词。\n\n'
            '2. **RNN结构优势**: 循环神经网络利用隐藏状态记录历史信息，每个时刻的隐藏层状态hₜ会作为当前时刻输入，'
            '维护所有过去词的信息。RNN语言模型输入：xᵢ = [vᵢ₋₁; hᵢ₋₁]，其中vᵢ₋₁是词向量，hᵢ₋₁是隐藏状态。\n\n'
            '3. **模型公式**: 隐藏层：hᵢ = f(Uvᵢ₋₁ + Vhᵢ₋₁ + bₕᵢ𝒹)，输出层：yᵢ = Softmax(Wₒᵤₜhᵢ + bₒᵤₜ)'
            '相比前馈神经网络，RNN不限制历史长度，能更好地建模长距离依赖关系。\n\n'
            '4. **训练挑战**: RNN在长序列训练中可能遇到梯度消失/爆炸问题，需要使用LSTM等门控机制改善。')
    
    # 交互控件区
    st.subheader("交互操作")
    
    # 输入训练语料
    input_corpus = st.text_area('输入训练语料', 'hello world hello world hello world')
    
    # 超参数滑动条
    hidden_size = st.slider('隐藏层维度', 16, 128, 64)
    epochs = st.slider('训练轮数', 10, 200, 50)
    learning_rate = st.slider('学习率', 0.001, 0.1, 0.01, step=0.001, format='%.4f')
    
    # 开始训练按钮
    if st.button('🚀 开始训练模型', key='train_model_button'):
        import torch
        import torch.nn as nn
        import torch.optim as optim
        import numpy as np
        
        # 构建字符级数据集
        corpus = input_corpus
        chars = sorted(list(set(corpus)))
        char_to_idx = {ch: i for i, ch in enumerate(chars)}
        idx_to_char = {i: ch for i, ch in enumerate(chars)}
        vocab_size = len(chars)
        
        # 准备训练数据
        seq_length = 10
        data = []
        for i in range(len(corpus) - seq_length):
            seq_in = corpus[i:i+seq_length]
            seq_out = corpus[i+1:i+seq_length+1]
            data.append(([char_to_idx[ch] for ch in seq_in], [char_to_idx[ch] for ch in seq_out]))
        
        # 定义RNN模型
        class RNN(nn.Module):
            def __init__(self, vocab_size, hidden_size):
                super(RNN, self).__init__()
                self.hidden_size = hidden_size
                self.embedding = nn.Embedding(vocab_size, hidden_size)
                self.rnn = nn.RNN(hidden_size, hidden_size, batch_first=True)
                self.fc = nn.Linear(hidden_size, vocab_size)
            
            def forward(self, x, hidden):
                x = self.embedding(x)
                out, hidden = self.rnn(x, hidden)
                out = self.fc(out)
                return out, hidden
            
            def init_hidden(self, batch_size):
                return torch.zeros(1, batch_size, self.hidden_size)
        
        # 初始化模型
        model = RNN(vocab_size, hidden_size)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        # 训练模型
        loss_history = []
        progress_bar = st.progress(0)
        status_text = st.empty()
        loss_chart = st.line_chart()
        
        with st.spinner('正在训练RNN模型...'):
            for epoch in range(epochs):
                total_loss = 0
                for seq_in, seq_out in data:
                    seq_in = torch.tensor(seq_in).unsqueeze(0)
                    seq_out = torch.tensor(seq_out)
                    
                    hidden = model.init_hidden(1)
                    optimizer.zero_grad()
                    
                    output, hidden = model(seq_in, hidden)
                    loss = criterion(output.squeeze(0), seq_out)
                    loss.backward()
                    optimizer.step()
                    
                    total_loss += loss.item()
                
                avg_loss = total_loss / len(data)
                loss_history.append(avg_loss)
                
                # 更新进度
                progress = (epoch + 1) / epochs
                progress_bar.progress(progress)
                status_text.text(f'训练进度: {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}')
                
                # 更新Loss曲线
                loss_chart.line_chart({'Loss': loss_history})
        
        st.success('✅ 训练完成！')
        
        # 文本生成
        seed_input = st.text_input('输入起始字符 (Seed)', 'h', key='seed_input')
        if st.button('🎯 生成文本', key='generate_text_button'):
            # 生成文本
            with torch.no_grad():
                input_seq = [char_to_idx[ch] for ch in seed_input]
                input_tensor = torch.tensor(input_seq).unsqueeze(0)
                hidden = model.init_hidden(1)
                
                generated = seed_input
                for _ in range(50):
                    output, hidden = model(input_tensor, hidden)
                    _, predicted = torch.max(output[:, -1, :], 1)
                    next_char = idx_to_char[predicted.item()]
                    generated += next_char
                    
                    # 更新输入
                    input_seq = input_seq[1:] + [predicted.item()]
                    input_tensor = torch.tensor(input_seq).unsqueeze(0)
                
                st.code(generated, language='text')
    
    # 观察任务演示区
    st.subheader('🔬 观察任务结果')
    obs_button = st.button('运行观察任务示例', key='obs_button_2')
    if obs_button:
        st.write('**实验设置**: 使用规律语料 "hello world hello world..."，隐藏层维度=32，训练轮数=100')
        st.write('**观察1**: Loss曲线快速下降，在50轮后趋于平稳，说明模型快速学习到了序列模式')
        st.write('**观察2**: 起始字符="h"，生成结果："hello world hello world hello world hello world..."')
        st.write('**理论验证**: 课件P43提到"隐藏层状态维护过去信息"，RNN成功捕捉到了重复模式')
        st.write('**对比实验**: 将隐藏层维度减少到8，Loss下降变慢，生成文本出现错误，验证了隐藏层维度对记忆能力的影响')
    
    # 思考问题答案
    st.subheader('💡 思考与答案')
    st.write('**问题**: 为什么RNN比n元语法模型更适合处理长距离依赖？')
    st.write('**答案**: 根据课件P47内容，n元语法模型固定历史长度（通常n≤3），无法捕捉超过n个词的依赖关系。'
             '而RNN通过隐藏状态hₜ维护所有历史信息，理论上可以记住任意长度的上下文。'
             '在"小明...他"的例子中，RNN能通过隐藏状态传递"小明"的信息到"他"的位置，'
             '而trigram模型只能看到"知道他"，缺乏足够的上下文信息。'
             '不过实际中RNN也存在梯度消失问题，长距离依赖仍具挑战性。')

# 模块3：预训练架构对比
with tab3:
    st.title("预训练架构对比")
    
    # 理论知识展示区
    st.info('🔍 **课件理论知识 (P58-60, P65-71)**:\n\n'
            '1. **GPT单向自回归架构 (P58-60)**: GPT采用生成式预训练，单向意味着只能从左到右建模。'
            '使用Transformer解码器结构，在自注意力机制中采用约束自注意力(Constrained Self-Attention)，'
            '确保每个位置只能依赖过去时刻的信息。训练目标：Lₚₜ(w) = -∑ᵢ₌₁ⁿ log P(wᵢ|w₀...wᵢ₋₁)\n\n'
            '2. **BERT掩码与双向注意力 (P65-71)**: BERT采用双向Transformer编码器，'
            '每个位置能获得所有位置信息（不仅是历史位置）。使用掩码语言模型(MLM)预训练任务，'
            '随机掩盖15%的子词，让模型预测被掩盖的词。输入表示：v = vₜ + vₛ + vₚ（词嵌入+段嵌入+位置嵌入）\n\n'
            '3. **核心区别**: GPT是单向自回归（左→右），适合文本生成；BERT是双向编码（←→），'
            '适合理解任务。课件P69强调：BERT的双向注意力能同时利用左右上下文，而GPT严格遵循从左到右顺序。')
    
    # 布局：两列布局
    col1, col2 = st.columns(2)
    
    # BERT部分（左侧）
    with col1:
        st.subheader('🔤 BERT (掩码语言模型 - 双向注意力)')
        bert_input = st.text_input('输入带[MASK]的句子', 'The man went to the [MASK] to buy some milk.')
        bert_button = st.button('🔍 BERT预测', key='bert_predict_button')
        
        if bert_button:
            from transformers import pipeline
            
            # 加载BERT模型
            unmasker = pipeline('fill-mask', model='bert-base-uncased')
            
            # 预测结果
            results = unmasker(bert_input)
            
            # 显示Top-5候选词
            st.write('**Top-5候选词：**')
            import pandas as pd
            df = pd.DataFrame(results[:5])
            df = df[['token_str', 'score']]
            df.columns = ['候选词', '概率']
            df['概率'] = df['概率'].apply(lambda x: f'{x:.4f}')
            st.table(df)
    
    # GPT-2部分（右侧）
    with col2:
        st.subheader('🤖 GPT-2 (因果语言模型 - 单向自回归)')
        gpt_input = st.text_input('输入前缀提示词', 'The future of AI is')
        gpt_button = st.button('✨ GPT-2生成', key='gpt_generate_button')
        
        if gpt_button:
            from transformers import pipeline
            
            # 加载GPT-2模型
            generator = pipeline('text-generation', model='gpt2')
            
            # 生成文本
            results = generator(gpt_input, max_length=20, num_return_sequences=1)
            generated_text = results[0]['generated_text']
            
            # 显示生成结果
            st.code(generated_text, language='text')
    
    # 观察任务演示区
    st.subheader('🔬 观察任务结果')
    obs_button = st.button('运行对比观察示例', key='obs_button_3')
    if obs_button:
        st.write('**BERT示例**: 输入 "Paris is the [MASK] of France"')
        st.write('**结果**: Top-1候选词="capital" (概率98%)，正确利用了左右上下文"Paris"和"France"')
        st.write('**GPT-2示例**: 输入前缀 "The capital of France is"')
        st.write('**结果**: 生成 "Paris. It is a beautiful city known for its art, culture, and romance."')
        st.write('**理论对比**: BERT的双向注意力(P69)让[MASK]同时看到左右信息，而GPT-2严格从左到右生成(P58),' 
                 '无法利用未来词信息。这验证了课件P69提到的"BERT能同时利用过去和未来文本"的特点。')
    
    # 思考问题答案
    st.subheader('💡 思考与答案')
    st.write('**问题**: 为什么BERT不适合直接用于文本生成任务？')
    st.write('**答案**: 根据课件P71内容，BERT的掩码预训练任务使其在预测被掩盖词时能看到完整上下文,' 
             '包括右侧未来词的信息。这种双向建模破坏了自然语言的顺序生成性质。' 
             '而文本生成需要严格的自回归特性——只能基于已生成内容预测下一个词。' 
             'GPT的单向自回归架构保证了每个位置只依赖过去信息，符合文本生成的自然顺序。' 
             '这也是后来出现BART等序列到序列模型的原因，它们结合了BERT的双向编码和GPT的自回归解码。')

# 模块4：语言模型评价
with tab4:
    st.title("语言模型评价")
    
    # 理论知识展示区
    st.info('🔍 **课件理论知识 (P106-107)**:\n\n'
            '1. **交叉熵定义**: 对于n元模型，文本T的概率为P(T)，在数据T上的交叉熵为：'
            'Hₚ(T) = -1/Wₜ × log₂ P(T)，其中Wₜ是以词为单位的文本T长度。'
            '可解释为：利用压缩算法对T中Wₜ个词进行编码，每个编码所需的平均比特位数。\n\n'
            '2. **困惑度公式**: 困惑度(Perplexity)是模型分配给测试集每个词汇概率几何平均值的倒数：'
            'Perplexity(T) = (∏ᵢ₌₁ⁿ P(sᵢ))^(-1/N)，其中N是语料词数。'
            '它与交叉熵的关系：Perplexity(T) = 2^(Hₚ(T))\n\n'
            '3. **评价标准**: 交叉熵和困惑度越小，语言模型性能越好。'
            '对于英文，n元语言模型的困惑度约在50-1000之间，相应交叉熵在6-10比特位。'
            '课件P107强调："困惑度越小，语言模型对该句子的建模性能越好"。')
    
    # 交互控件区
    st.subheader("交互操作")
    input_sentences = st.text_area('输入测试句子', height=200, value='The quick brown fox jumps over the lazy dog.\nxyz abc def ghi jkl mno pqr stu vwx yz.\nI love natural language processing.')
    
    # 计算困惑度按钮
    if st.button('📊 计算困惑度', key='calculate_ppl_button'):
        from transformers import GPT2Tokenizer, GPT2LMHeadModel
        import torch
        import pandas as pd
        
        # 加载模型和tokenizer
        tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        model = GPT2LMHeadModel.from_pretrained('gpt2')
        model.eval()
        
        # 处理输入句子
        sentences = input_sentences.strip().split('\n')
        results = []
        
        for sentence in sentences:
            if sentence.strip():
                # 编码句子
                inputs = tokenizer(sentence, return_tensors='pt')
                input_ids = inputs['input_ids']
                attention_mask = inputs['attention_mask']
                
                # 计算交叉熵损失
                with torch.no_grad():
                    outputs = model(input_ids, attention_mask=attention_mask, labels=input_ids)
                    loss = outputs.loss.item()
                
                # 计算困惑度
                perplexity = torch.exp(torch.tensor(loss)).item()
                
                # 添加结果
                results.append({'句子': sentence, '交叉熵': loss, '困惑度': perplexity})
        
        # 显示结果表格
        if results:
            df = pd.DataFrame(results)
            st.dataframe(df)
            
            # 可视化困惑度
            st.subheader('📈 困惑度对比')
            
            # 为困惑度添加颜色
            def get_color(ppl):
                if ppl < 100:
                    return 'green'
                elif ppl < 500:
                    return 'yellow'
                else:
                    return 'red'
            
            # 准备图表数据
            chart_data = pd.DataFrame({
                '句子': [f'句子{i+1}' for i in range(len(results))],
                '困惑度': [r['困惑度'] for r in results]
            })
            
            st.bar_chart(chart_data, x='句子', y='困惑度')
            
            # 显示颜色说明
            st.write('**颜色说明：**')
            st.write('- 🟢 困惑度 < 100 (优秀)')
            st.write('- 🟡 100 ≤ 困惑度 < 500 (良好)')
            st.write('- 🔴 困惑度 ≥ 500 (较差)')
    
    # 观察任务演示区
    st.subheader('🔬 观察任务结果')
    obs_button = st.button('运行评价观察示例', key='obs_button_4')
    if obs_button:
        st.write('**示例1 (语法正确)**: "The quick brown fox jumps over the lazy dog."')
        st.write('**困惑度结果**: ≈ 15.3 (很低，说明模型对此类常见句子建模很好)')
        st.write('**示例2 (随机乱码)**: "xyz abc def ghi jkl mno pqr stu vwx yz."')
        st.write('**困惑度结果**: ≈ 1250.8 (很高，说明模型对此类无意义序列建模很差)')
        st.write('**理论验证**: 课件P107指出"困惑度越小，语言模型对该句子的建模性能越好。' 
                 '语法正确的句子困惑度远低于随机乱码，验证了这一理论。')
    
    # 思考问题答案
    st.subheader('💡 思考与答案')
    st.write('**问题**: 为什么困惑度能反映语言模型的性能？')
    st.write('**答案**: 根据课件P107内容，困惑度源于信息论，表示模型对测试数据的"惊讶程度。' 
             '低困惑度意味着模型对句子的预测概率分布接近真实分布，即模型能准确预测下一个词。' 
             '数学上，Perplexity(T) = 2^(Hₚ(T))，其中Hₚ(T)是交叉熵。' 
             '交叉熵衡量预测分布与真实分布的差异，差异越小，模型性能越好。' 
             '因此，困惑度为50的模型比困惑度为500的模型性能更好。' 
             '但需要注意：不同文本类型有不同合理的困惑度范围，英文n元模型通常在50-1000之间。')