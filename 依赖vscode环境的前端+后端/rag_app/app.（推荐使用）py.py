# app.py
import requests
import json
import torch
import os
import jieba
import numpy as np
from transformers import BertTokenizer, BertModel, BertForSequenceClassification
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS

# --- 1. Flask 应用初始化 ---
app = Flask(__name__)
CORS(app) # 允许跨域请求

# --- 2. 全局变量和模型加载 (应用启动时执行一次) ---
print("正在初始化模型和设置...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用的设备: {device}")

# 2.1 BERT 模型用于文本编码 (RAG检索)
# 这些模型将用于对知识库段落和用户问题进行编码，以计算相似度
tokenizer_retrieval = None
model_retrieval = None
try:
    print("正在加载用于检索的BERT模型 (bert-base-chinese)...")
    tokenizer_retrieval = BertTokenizer.from_pretrained('bert-base-chinese')
    model_retrieval = BertModel.from_pretrained('bert-base-chinese')
    model_retrieval.to(device)
    model_retrieval.eval() # 设置为评估模式，关闭dropout等
    print("检索BERT模型加载成功。")
except Exception as e:
    print(f"加载检索BERT模型失败: {e}")

# 2.2 BERT 模型用于问题分类 (任务护栏)
# 这些模型用于判断用户问题是否与特定主题相关 (例如“工高班”)
tokenizer_classification = None
model_classification = None
# 【重要】请将以下路径替换为您的实际文件路径
TOKENIZER_CLASSIFICATION_PATH = '/Users/zhangmingyi/Desktop/RAG/F_3240105114_zhangmingyi/Task4/tokenizer.pkl'  # 【请替换为您自己的路径】
MODEL_CLASSIFICATION_PATH = '/Users/zhangmingyi/Desktop/RAG/F_3240105114_zhangmingyi/Task4/question_classifier_model3.pth' # 【请替换为您自己的路径】

try:
    print(f"正在从 '{TOKENIZER_CLASSIFICATION_PATH}' 加载分类器分词器...")
    if os.path.exists(TOKENIZER_CLASSIFICATION_PATH):
        tokenizer_classification = joblib.load(TOKENIZER_CLASSIFICATION_PATH)
        print("分类器分词器加载成功。")
    else:
        print(f"错误: 分类器分词器文件未找到于 '{TOKENIZER_CLASSIFICATION_PATH}'")

    print(f"正在从 '{MODEL_CLASSIFICATION_PATH}' 加载分类器模型...")
    if os.path.exists(MODEL_CLASSIFICATION_PATH) and tokenizer_classification is not None:
        # 确保分类模型与分词器匹配。如果您的分类器是基于 'bert-base-uncased' 训练的，
        # 并且您的 tokenizer_classification 也是对应的，那么这里应该使用 'bert-base-uncased'。
        # 如果您的 RAG 主要处理中文，且分类器也处理中文问题，'bert-base-chinese' 更合适。
        # 假设您的分类器是为中文训练的。
        model_classification_instance = BertForSequenceClassification.from_pretrained('bert-base-chinese', num_labels=2)
        model_classification_instance.load_state_dict(torch.load(MODEL_CLASSIFICATION_PATH, map_location=device))
        model_classification_instance.to(device)
        model_classification_instance.eval()
        model_classification = model_classification_instance # 赋值给全局变量
        print("分类器模型加载成功。")
    elif not os.path.exists(MODEL_CLASSIFICATION_PATH):
        print(f"错误: 分类器模型文件未找到于 '{MODEL_CLASSIFICATION_PATH}'")
    elif tokenizer_classification is None:
        print("错误: 分类器分词器加载失败，因此分类器模型未加载。")

except Exception as e:
    print(f"加载分类模型或分词器失败: {e}")

# 2.3 知识库数据 (由 /load_knowledge 接口填充)
KB_CORPUS = [] # 存储所有段落的列表
KB_ARTICLE_MAP = {} # 记录段落归属文章的映射
KB_BM25 = None # BM25 模型实例
KB_BERT_EMBEDDINGS = None # 所有段落的BERT向量
IS_KB_LOADED = False # 知识库加载状态标志

# 2.4 LLM API 配置
GENERATE_API_URL = "https://api.zchat.tech/v1/chat/completions" # 这是您脚本中提供的URL

# --- 3. 辅助函数 (源自或改编自 chatbot.py) ---

def load_knowledge_base_from_file(file_path: str):
    """从指定文件路径加载知识库文章。"""
    print(f"尝试从 '{file_path}' 加载知识库...")
    knowledge_base_articles = []
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
            articles_raw = content.split("--------------------------------------------------")
            for article_text in articles_raw:
                stripped_article = article_text.strip()
                if stripped_article:
                    knowledge_base_articles.append(stripped_article)
        if not knowledge_base_articles:
            print(f"警告: 在 '{file_path}' 中未找到有效文章 (使用 '----' 分隔后)。")
        else:
            print(f"从 '{file_path}' 加载了 {len(knowledge_base_articles)} 篇文章。")
        return knowledge_base_articles
    except FileNotFoundError:
        print(f"错误: 知识库文件 '{file_path}' 未找到。")
        return None
    except Exception as e:
        print(f"读取知识库文件 '{file_path}' 时发生错误: {e}")
        return None

def split_into_paragraphs(text: str, max_length: int = 300):
    """将文本分割成大致固定长度的段落。"""
    sentences = text.split("。") # 以句号分割句子
    paragraphs = []
    current_paragraph_sentences = []
    current_length = 0
    for sentence in sentences:
        sentence_clean = sentence.strip()
        if not sentence_clean:
            continue
        
        current_paragraph_sentences.append(sentence_clean)
        current_length += len(sentence_clean)
        
        if current_length >= max_length and current_paragraph_sentences:
            paragraphs.append("。".join(current_paragraph_sentences) + "。")
            current_paragraph_sentences = []
            current_length = 0
            
    if current_paragraph_sentences: # 处理剩余的句子
        paragraphs.append("。".join(current_paragraph_sentences) + "。")
    
    # 过滤掉可能的空段落
    return [p for p in paragraphs if p.strip() and p != "。"]


def encode_text_for_retrieval(text: str):
    """使用检索模型对文本进行编码，生成BERT向量。"""
    if tokenizer_retrieval is None or model_retrieval is None:
        raise ValueError("检索BERT模型或分词器未成功加载。")
    inputs = tokenizer_retrieval(text, return_tensors='pt', padding=True, truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()} # 将输入数据移动到指定设备
    with torch.no_grad(): # 不计算梯度，节省内存和计算
        outputs = model_retrieval(**inputs)
    # 使用平均池化获取句子/段落的向量表示
    embeddings = outputs.last_hidden_state.mean(dim=1)
    return embeddings.squeeze().cpu().detach().numpy() # 移动到CPU并转为numpy数组

def preprocess_knowledge_base_for_flask(knowledge_base_articles: list):
    """预处理加载的知识库文章，构建BM25索引和BERT向量。"""
    global KB_CORPUS, KB_ARTICLE_MAP, KB_BM25, KB_BERT_EMBEDDINGS
    
    print("开始预处理知识库...")
    local_corpus = []
    local_article_map = {}
    local_bm25_corpus = []

    if not knowledge_base_articles:
        print("警告: 传入的知识库文章列表为空。")
        return False

    for article_idx, article_text in enumerate(knowledge_base_articles):
        if not isinstance(article_text, str) or not article_text.strip():
            print(f"跳过无效的文章数据 (索引: {article_idx})。")
            continue
        paragraphs = split_into_paragraphs(article_text)
        for para_text in paragraphs:
            if para_text.strip(): # 确保段落不为空
                local_corpus.append(para_text)
                local_article_map[len(local_corpus) - 1] = article_text # 映射段落到原文
                local_bm25_corpus.append(list(jieba.cut(para_text))) # 为BM25分词
    
    if not local_corpus:
        print("错误: 未能从知识库文章中生成任何有效段落。")
        return False

    KB_CORPUS = local_corpus
    KB_ARTICLE_MAP = local_article_map
    
    try:
        print(f"正在为 {len(local_bm25_corpus)} 个段落构建BM25索引...")
        KB_BM25 = BM25Okapi(local_bm25_corpus)
        print("BM25索引构建完成。")
    except Exception as e:
        print(f"构建BM25索引失败: {e}")
        return False

    try:
        print(f"正在为 {len(KB_CORPUS)} 个段落计算BERT嵌入...")
        # 注意：如果段落非常多，这一步可能会非常耗时且消耗大量内存
        bert_embeddings_list = [encode_text_for_retrieval(p) for p in KB_CORPUS]
        KB_BERT_EMBEDDINGS = np.array(bert_embeddings_list)
        print(f"BERT嵌入计算完成，形状: {KB_BERT_EMBEDDINGS.shape}")
    except Exception as e:
        print(f"计算BERT嵌入失败: {e}")
        return False
        
    print("知识库预处理完成。")
    return True

def retrieve_from_kb_flask(question: str, top_n: int = 3):
    """从已加载和预处理的知识库中检索与问题最相关的top_n个段落。"""
    if not IS_KB_LOADED or KB_BM25 is None or KB_BERT_EMBEDDINGS is None or not KB_CORPUS:
        print("错误: 知识库未加载或预处理不完整，无法执行检索。")
        return []
    
    print(f"正在为问题 '{question[:30]}...' 执行BM25召回...")
    query_tokens = list(jieba.cut(question))
    bm25_scores = KB_BM25.get_scores(query_tokens)
    
    # 获取BM25分数最高的N个候选段落的索引 (例如取10个进行精排)
    num_bm25_candidates = min(10, len(KB_CORPUS))
    if num_bm25_candidates == 0:
        print("警告: 知识库中没有段落可供BM25召回。")
        return []
    top_indices_bm25 = np.argsort(bm25_scores)[::-1][:num_bm25_candidates]

    print(f"BM25召回了 {len(top_indices_bm25)} 个候选段落。正在进行BERT精排...")
    query_embedding = encode_text_for_retrieval(question).reshape(1, -1)
    
    # 从全局嵌入中获取候选段落的嵌入
    candidate_bert_embeddings = KB_BERT_EMBEDDINGS[top_indices_bm25]
    
    if candidate_bert_embeddings.shape[0] == 0:
        print("警告: BM25召回的候选段落没有有效的BERT嵌入。")
        return []

    bert_similarity_scores = cosine_similarity(query_embedding, candidate_bert_embeddings)[0]
    
    # 将BM25选出的原始索引与BERT分数配对并排序
    ranked_results_info = sorted(zip(top_indices_bm25, bert_similarity_scores), key=lambda x: x[1], reverse=True)
    
    final_results = []
    for original_corpus_idx, score in ranked_results_info[:top_n]:
        final_results.append({
            "paragraph": KB_CORPUS[original_corpus_idx],
            "article": KB_ARTICLE_MAP.get(original_corpus_idx, "未知文章来源"), # 安全获取
            "score": float(score) # 确保是Python float类型，便于JSON序列化
        })
    print(f"BERT精排完成，返回 {len(final_results)} 个结果。")
    return final_results

def generate_llm_answer(question: str, retrieved_content_str: str, llm_api_key: str):
    """调用外部LLM API生成回答。"""
    if not llm_api_key:
        print("错误: LLM API密钥未提供。")
        return "错误：LLM API密钥是必需的，但未提供。"

    print(f"正在使用API密钥 '{llm_api_key[:7]}...' 调用LLM API...")
    dynamic_headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {llm_api_key}"
    }
    payload = {
        "model": "gpt-3.5-turbo", # 或您希望使用的模型
        "messages": [
            {"role": "system", "content": "你是一个基于知识库的问答助手。请根据用户的问题和提供的参考信息来回答。如果参考信息不足以回答，请说明你无法根据现有信息回答。"},
            {"role": "user", "content": f"问题：{question}\n\n参考信息：\n{retrieved_content_str}"}
        ],
        "temperature": 0.7 # 可以调整以控制创造性
    }
    try:
        response = requests.post(GENERATE_API_URL, headers=dynamic_headers, data=json.dumps(payload), timeout=45) # 增加超时
        response.raise_for_status() # 如果HTTP状态码是4xx或5xx，则抛出异常
        response_data = response.json()
        
        choices = response_data.get("choices")
        if choices and len(choices) > 0:
            message = choices[0].get("message")
            if message and "content" in message:
                print("LLM API成功返回回答。")
                return message["content"]
        print(f"警告: LLM API响应格式不符合预期: {response_data}")
        return "无法从LLM获取有效回答，响应格式不正确。"
    except requests.exceptions.Timeout:
        print("错误: 请求LLM API超时。")
        return "请求语言模型超时，请稍后再试。"
    except requests.exceptions.HTTPError as http_err:
        print(f"错误: LLM API HTTP错误: {http_err} - 响应内容: {response.text}")
        return f"请求语言模型API时发生HTTP错误: {http_err}"
    except Exception as err:
        print(f"错误: 调用LLM API时发生其他错误: {err}")
        return f"调用语言模型API时发生未知错误: {err}"

def predict_question_type(question_text: str):
    """使用分类模型预测问题类型。"""
    if model_classification is None or tokenizer_classification is None:
        print("警告: 分类模型或分词器未加载。默认问题为相关类型 (1)。")
        return 1 # 如果模型加载失败，默认认为是相关问题
    
    print(f"正在对问题 '{question_text[:30]}...' 进行分类...")
    model_classification.eval() # 确保模型处于评估模式
    
    encoding = tokenizer_classification.encode_plus(
        question_text,
        add_special_tokens=True,
        max_length=64, # 确保此长度与训练分类器时使用的长度一致
        truncation=True,
        padding='max_length',
        return_attention_mask=True,
        return_tensors='pt'
    )
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    with torch.no_grad():
        outputs = model_classification(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        prediction = torch.argmax(logits, dim=-1).item()
    print(f"问题分类结果: {prediction}")
    return prediction

# --- 4. Flask API 端点定义 ---

@app.route('/load_knowledge', methods=['POST'])
def handle_load_knowledge():
    """
    处理加载知识库的请求。
    前端应发送包含 'knowledge_file_path' 的JSON。
    """
    global IS_KB_LOADED
    
    data = request.json
    if not data or 'knowledge_file_path' not in data:
        return jsonify({"status": "error", "message": "请求体中缺少 'knowledge_file_path'。"}), 400
    
    kb_file_path = data['knowledge_file_path']
    print(f"API /load_knowledge: 收到加载请求，文件路径: '{kb_file_path}'")

    if not isinstance(kb_file_path, str) or not kb_file_path.strip():
        return jsonify({"status": "error", "message": "提供的知识库文件路径无效。"}), 400

    # 【安全警告】直接使用前端提供的路径加载本地文件存在安全风险。
    # 在生产环境中，应严格校验此路径或使用更安全的文件处理机制。
    # 例如，确保路径在预期的、安全的目录下。
    if not os.path.isabs(kb_file_path): # 简单检查是否是绝对路径 (可以更严格)
         print(f"警告: 提供的知识库路径 '{kb_file_path}' 不是绝对路径。这可能导致问题。")
    
    if not os.path.exists(kb_file_path) or not os.path.isfile(kb_file_path):
        print(f"错误: 知识库文件 '{kb_file_path}' 不存在或不是一个文件。")
        IS_KB_LOADED = False
        return jsonify({"status": "error", "message": f"知识库文件路径 '{kb_file_path}' 无效或文件不存在。"}), 400

    try:
        knowledge_base_articles = load_knowledge_base_from_file(kb_file_path)
        if knowledge_base_articles is None: # load_knowledge_base_from_file 内部已处理 FileNotFoundError
             IS_KB_LOADED = False
             return jsonify({"status": "error", "message": "无法从指定路径加载知识库文章内容。"}), 500

        if not preprocess_knowledge_base_for_flask(knowledge_base_articles):
            IS_KB_LOADED = False
            # preprocess_knowledge_base_for_flask 内部会打印具体错误
            return jsonify({"status": "error", "message": "知识库预处理失败，请查看服务器日志获取详情。"}), 500
            
        IS_KB_LOADED = True
        message = f"知识库 '{os.path.basename(kb_file_path)}' 加载并预处理成功，包含 {len(KB_CORPUS) if KB_CORPUS else 0} 个段落。"
        print(message)
        return jsonify({"status": "success", "message": message}), 200
    except Exception as e:
        IS_KB_LOADED = False
        print(f"处理 /load_knowledge 请求时发生意外错误: {e}")
        return jsonify({"status": "error", "message": f"加载知识库时发生服务器内部错误: {str(e)}"}), 500

@app.route('/ask', methods=['POST'])
def handle_ask():
    """
    处理用户问答请求。
    前端应发送包含 'question' 和 'llm_api_key' 的JSON。
    【修改】现在返回包含 'answer' 和 'retrieved_docs' 的JSON。
    """
    if not IS_KB_LOADED:
        # 返回错误时也包含空的 retrieved_docs
        return jsonify({"answer": "知识库尚未加载，请先通过 /load_knowledge 接口加载知识库。", "retrieved_docs": []}), 400

    data = request.json
    if not data:
         # 返回错误时也包含空的 retrieved_docs
        return jsonify({"answer": "无效的请求体。", "retrieved_docs": []}), 400

    user_question = data.get('question')
    llm_api_key = data.get('llm_api_key')

    if not user_question:
         # 返回错误时也包含空的 retrieved_docs
        return jsonify({"answer": "请求体中缺少 'question'。", "retrieved_docs": []}), 400
    if not llm_api_key:
         # 返回错误时也包含空的 retrieved_docs
        return jsonify({"answer": "请求体中缺少 'llm_api_key'。", "retrieved_docs": []}), 400

    print(f"API /ask: 收到问题: '{user_question[:50]}...' 使用 API Key: '{llm_api_key[:7]}...'")
    final_answer = ""
    retrieved_docs_for_response = [] # 初始化用于返回的检索文档列表

    try:
        # 1. 问题分类 (任务护栏)
        if model_classification is None or tokenizer_classification is None:
            print("警告: 分类模型未加载，将跳过问题分类并直接尝试回答。")
            question_type = 1 # 假设相关
        else:
            question_type = predict_question_type(user_question)

        print(f"问题 '{user_question[:30]}...' 被分类为类型: {question_type}")

        # 2. 根据分类结果执行 RAG 或拒绝回答
        is_relevant_or_override = (question_type == 1) or \
                                  (question_type == 0 and ("工高班" in user_question or "实践团" in user_question or "工高" in user_question))

        if is_relevant_or_override:
            if question_type == 0: print("关键词覆盖触发，执行RAG流程...")
            else: print("问题相关，执行RAG流程...")

            # 【关键】执行检索，并将结果保存在 retrieved_docs_for_response
            retrieved_docs = retrieve_from_kb_flask(user_question)
            retrieved_docs_for_response = retrieved_docs # 保存检索结果以返回给前端

            if not retrieved_docs:
                context_for_llm = "未从知识库中检索到与您问题直接相关的信息。"
                print("未检索到相关文档。")
                final_answer = generate_llm_answer(user_question, "没有特定的参考信息。", llm_api_key)
            else:
                context_for_llm = "\n\n".join([doc["paragraph"] for doc in retrieved_docs])
                print(f"为LLM检索到的上下文 (前200字符): {context_for_llm[:200]}...")
                final_answer = generate_llm_answer(user_question, context_for_llm, llm_api_key)

        else: # 问题不相关且无关键词覆盖
            print("问题不相关且无关键词覆盖，拒绝回答。")
            final_answer = "对不起，我只能回答与工高班相关的问题。请问你有其他关于工高班的问题吗？"
            retrieved_docs_for_response = [] # 明确设置为空列表

    except Exception as e:
        print(f"处理 /ask 请求时发生意外错误: {e}")
        print(traceback.format_exc())
        final_answer = "处理您的问题时发生服务器内部错误。"
        # 即使出错，也返回一个包含错误答案和空文档列表的JSON
        return jsonify({"answer": final_answer, "retrieved_docs": []}), 500

    # 【重要修改】成功处理后，返回最终答案 和 检索到的文档列表
    return jsonify({"answer": final_answer, "retrieved_docs": retrieved_docs_for_response}), 200

# --- 5. 运行 Flask 应用 ---
if __name__ == '__main__':
    # 确保核心模型已加载，否则服务无意义
    if not (tokenizer_retrieval and model_retrieval):
        print("错误：核心的检索BERT模型或分词器未能加载。Flask服务无法启动。")
    else:
        print("所有必要的模型组件似乎已加载或有处理机制。")
        print("启动Flask开发服务器...")
        # host='0.0.0.0' 使服务可以从网络中的其他计算机访问 (如果防火墙允许)
        # debug=True 非常适合开发，它会自动重载代码更改并提供有用的调试信息
        # 但在生产环境中，debug 模式必须关闭，并使用生产级WSGI服务器 (如 Gunicorn)
        app.run(host='0.0.0.0', port=5000, debug=True)
