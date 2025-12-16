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
from flask import Flask, request, jsonify # Removed send_from_directory for now
from flask_cors import CORS
import traceback
from werkzeug.utils import secure_filename # For secure filename handling

# --- 1. Flask 应用初始化 ---
app = Flask(__name__)
CORS(app) # Allow cross-origin requests

# --- Configuration ---
# 【重要】设置存储上传文件的目录 (确保此目录存在或代码创建它)
UPLOAD_FOLDER = 'uploads'
# 【重要】设置允许上传的文件扩展名
ALLOWED_EXTENSIONS = {'txt'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure the upload directory exists
if not os.path.exists(UPLOAD_FOLDER):
    try:
        os.makedirs(UPLOAD_FOLDER)
        print(f"Created upload folder at: {os.path.abspath(UPLOAD_FOLDER)}")
    except OSError as e:
        print(f"Error creating upload folder '{UPLOAD_FOLDER}': {e}")
        # Decide if the app should exit or continue without upload functionality
        # exit(1) # Or handle appropriately

# --- 2. 全局变量和模型加载 ---
print("正在初始化模型和设置...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用的设备: {device}")

# 2.1 Retrieval Model
tokenizer_retrieval = None
model_retrieval = None
try:
    print("正在加载用于检索的BERT模型 (bert-base-chinese)...")
    tokenizer_retrieval = BertTokenizer.from_pretrained('bert-base-chinese')
    model_retrieval = BertModel.from_pretrained('bert-base-chinese')
    model_retrieval.to(device)
    model_retrieval.eval()
    print("检索BERT模型加载成功。")
except Exception as e:
    print(f"加载检索BERT模型失败: {e}")

# 2.2 Classification Model
tokenizer_classification = None
model_classification = None
# 【重要】请将以下路径替换为 *服务器上* 的实际文件路径
TOKENIZER_CLASSIFICATION_PATH = '/Users/zhangmingyi/Desktop/RAG/F_3240105114_zhangmingyi/Task4/tokenizer.pkl'  # 【请替换为服务器路径】
MODEL_CLASSIFICATION_PATH = '/Users/zhangmingyi/Desktop/RAG/F_3240105114_zhangmingyi/Task4/question_classifier_model3.pth' # 【请替换为服务器路径】

try:
    print(f"正在从 '{TOKENIZER_CLASSIFICATION_PATH}' 加载分类器分词器...")
    if os.path.exists(TOKENIZER_CLASSIFICATION_PATH):
        tokenizer_classification = joblib.load(TOKENIZER_CLASSIFICATION_PATH)
        print("分类器分词器加载成功。")
    else:
        print(f"错误: 分类器分词器文件未找到于 '{TOKENIZER_CLASSIFICATION_PATH}'")

    print(f"正在从 '{MODEL_CLASSIFICATION_PATH}' 加载分类器模型...")
    if os.path.exists(MODEL_CLASSIFICATION_PATH) and tokenizer_classification is not None:
        # 【重要】确保模型名称与权重匹配 ('bert-base-uncased' 或 'bert-base-chinese')
        model_classification_instance = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2) # 假设是uncased
        model_classification_instance.load_state_dict(torch.load(MODEL_CLASSIFICATION_PATH, map_location=device))
        model_classification_instance.to(device)
        model_classification_instance.eval()
        model_classification = model_classification_instance
        print("分类器模型加载成功。")
    elif not os.path.exists(MODEL_CLASSIFICATION_PATH):
         print(f"错误: 分类器模型文件未找到于 '{MODEL_CLASSIFICATION_PATH}'")
    elif tokenizer_classification is None:
         print("错误: 分类器分词器加载失败，因此分类器模型未加载。")

except Exception as e:
    print(f"加载分类模型或分词器时发生错误: {e}")
    print(traceback.format_exc())

# 2.3 Knowledge Base Data
KB_CORPUS = []
KB_ARTICLE_MAP = {}
KB_BM25 = None
KB_BERT_EMBEDDINGS = None
IS_KB_LOADED = False
CURRENT_KB_FILENAME = None # Record the currently loaded KB filename

# 2.4 LLM API Configuration
GENERATE_API_URL = "https://api.zchat.tech/v1/chat/completions"

# --- 3. 辅助函数 ---
# load_knowledge_base_from_file, split_into_paragraphs, encode_text_for_retrieval,
# preprocess_knowledge_base_for_flask, retrieve_from_kb_flask, generate_llm_answer,
# predict_question_type functions remain the same as in the previous corrected version
# ('flask_backend_app_py_v4_retrieval_fix').
# Make sure you have the full, correct implementations of these functions here.
# ... (Paste the full helper functions from the previous version here) ...
# --- Example placeholder for required functions ---
def load_knowledge_base_from_file(file_path: str):
    """从指定文件路径加载知识库文章。"""
    print(f"尝试从 '{file_path}' 加载知识库...")
    knowledge_base_articles = []
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
            articles_raw = content.split("--------------------------------------------------")
            knowledge_base_articles = [article.strip() for article in articles_raw if article.strip()]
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
    if not isinstance(text, str): return []
    sentences = text.split("。")
    paragraphs = []
    current_paragraph_sentences = []
    current_length = 0
    for sentence in sentences:
        sentence_clean = sentence.strip()
        if not sentence_clean: continue
        if current_length + len(sentence_clean) > max_length and current_paragraph_sentences:
            paragraphs.append("。".join(current_paragraph_sentences) + "。")
            current_paragraph_sentences = [sentence_clean]
            current_length = len(sentence_clean)
        else:
            current_paragraph_sentences.append(sentence_clean)
            current_length += len(sentence_clean)
    if current_paragraph_sentences:
        paragraphs.append("。".join(current_paragraph_sentences) + "。")
    return [p for p in paragraphs if p.strip() and p != "。"]

def encode_text_for_retrieval(text: str):
    """使用检索模型对文本进行编码，生成BERT向量。"""
    if tokenizer_retrieval is None or model_retrieval is None:
        raise ValueError("检索BERT模型或分词器未成功加载。")
    if not isinstance(text, str): text = str(text)
    inputs = tokenizer_retrieval(text, return_tensors='pt', padding=True, truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model_retrieval(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1)
    return embeddings.squeeze().cpu().detach().numpy()

def preprocess_knowledge_base_for_flask(knowledge_base_articles: list):
    """预处理加载的知识库文章，构建BM25索引和BERT向量。"""
    global KB_CORPUS, KB_ARTICLE_MAP, KB_BM25, KB_BERT_EMBEDDINGS
    print("开始预处理知识库...")
    local_corpus = []
    local_article_map = {}
    local_bm25_corpus = []
    if not knowledge_base_articles: return False
    print("正在分割段落并准备BM25语料...")
    article_count = 0
    for article_idx, article_text in enumerate(knowledge_base_articles):
        if not isinstance(article_text, str) or not article_text.strip(): continue
        article_count += 1
        paragraphs = split_into_paragraphs(article_text)
        if not paragraphs: continue
        for para_text in paragraphs:
            current_corpus_index = len(local_corpus)
            local_corpus.append(para_text)
            local_article_map[current_corpus_index] = article_text
            try:
                 tokens = list(jieba.cut(para_text))
                 local_bm25_corpus.append(tokens if tokens else [" "])
            except Exception as e:
                 print(f"错误: 对段落 '{para_text[:20]}...' 进行jieba分词时出错: {e}")
                 local_bm25_corpus.append([" "])
    if not local_corpus: return False
    print(f"段落分割完成，共 {len(local_corpus)} 个段落。")
    if len(local_bm25_corpus) != len(local_corpus): return False
    try:
        print(f"正在为 {len(local_bm25_corpus)} 个段落构建BM25索引...")
        KB_BM25 = BM25Okapi(local_bm25_corpus)
        print("BM25索引构建完成。")
    except Exception as e: print(f"构建BM25索引失败: {e}"); return False
    try:
        print(f"正在为 {len(local_corpus)} 个段落计算BERT嵌入...")
        batch_size = 16
        bert_embeddings_list = []
        for i in range(0, len(local_corpus), batch_size):
            batch_texts = local_corpus[i:i+batch_size]
            batch_embeddings = [encode_text_for_retrieval(p) for p in batch_texts]
            bert_embeddings_list.extend(batch_embeddings)
            print(f"  已处理 {min(i+batch_size, len(local_corpus))}/{len(local_corpus)} 段落的嵌入...")
        KB_BERT_EMBEDDINGS = np.array(bert_embeddings_list)
        print(f"BERT嵌入计算完成，形状: {KB_BERT_EMBEDDINGS.shape}")
    except Exception as e: print(f"计算BERT嵌入失败: {e}"); print(traceback.format_exc()); return False
    KB_CORPUS = local_corpus
    KB_ARTICLE_MAP = local_article_map
    print("知识库预处理完成。")
    return True

def retrieve_from_kb_flask(question: str, top_n: int = 3):
    """从已加载知识库中检索top_n个相关段落(BM25+BERT)。"""
    if not IS_KB_LOADED or KB_BM25 is None or KB_BERT_EMBEDDINGS is None or not KB_CORPUS: return []
    print(f"正在为问题 '{question[:30]}...' 执行BM25召回...")
    try:
        query_tokens = list(jieba.cut(question)); query_tokens = query_tokens if query_tokens else [question]
        bm25_scores = KB_BM25.get_scores(query_tokens)
    except Exception as e: print(f"错误: BM25计算分数时出错: {e}"); return []
    num_total_paragraphs = len(KB_CORPUS); num_bm25_candidates = min(10, num_total_paragraphs)
    if num_bm25_candidates <= 0: return []
    top_indices_bm25 = np.argsort(bm25_scores)[::-1][:num_bm25_candidates]
    print(f"BM25召回了 {len(top_indices_bm25)} 个候选段落索引: {top_indices_bm25}")
    print(f"正在进行BERT精排...")
    try: query_embedding = encode_text_for_retrieval(question).reshape(1, -1)
    except Exception as e: print(f"错误: 对问题进行BERT编码时出错: {e}"); return []
    valid_indices = [idx for idx in top_indices_bm25 if 0 <= idx < len(KB_BERT_EMBEDDINGS)]
    if not valid_indices: return []
    candidate_bert_embeddings = KB_BERT_EMBEDDINGS[valid_indices]
    if candidate_bert_embeddings.shape[0] == 0: return []
    try: bert_similarity_scores = cosine_similarity(query_embedding, candidate_bert_embeddings)[0]
    except Exception as e: print(f"错误: 计算余弦相似度时出错: {e}"); return []
    ranked_results_info = sorted(zip(valid_indices, bert_similarity_scores), key=lambda x: x[1], reverse=True)
    print(f"BERT精排后的候选 (索引, 分数): {[(idx, f'{score:.4f}') for idx, score in ranked_results_info]}")
    final_results = []
    retrieved_indices = set()
    for original_corpus_idx, score in ranked_results_info:
         if original_corpus_idx not in retrieved_indices and len(final_results) < top_n:
            final_results.append({"paragraph": KB_CORPUS[original_corpus_idx], "score": float(score)})
            retrieved_indices.add(original_corpus_idx)
    print(f"BERT精排完成，返回 {len(final_results)} 个结果。")
    return final_results

def generate_llm_answer(question: str, retrieved_content_str: str, llm_api_key: str):
    """调用外部LLM API生成回答。"""
    if not llm_api_key: return "错误：LLM API密钥是必需的，但未提供。"
    print(f"正在使用API密钥 '{llm_api_key[:7]}...' 调用LLM API...")
    dynamic_headers = {"Content-Type": "application/json", "Authorization": f"Bearer {llm_api_key}"}
    prompt = f"""基于以下参考信息来回答用户的问题。请充分利用参考信息，如果信息足够，请直接根据信息回答。如果参考信息不包含答案或不足以回答，请明确说明无法根据提供的知识库信息回答，不要猜测。\n\n参考信息:\n\"\"\"\n{retrieved_content_str if retrieved_content_str else "无特定参考信息。"}\n\"\"\"\n\n用户问题: {question}\n回答:"""
    payload = {"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": prompt}], "temperature": 0.5}
    try:
        response = requests.post(GENERATE_API_URL, headers=dynamic_headers, data=json.dumps(payload), timeout=60)
        response.raise_for_status()
        response_data = response.json()
        choices = response_data.get("choices")
        if choices and len(choices) > 0:
            message = choices[0].get("message")
            if message and "content" in message: print("LLM API成功返回回答。"); return message["content"].strip()
        print(f"警告: LLM API响应格式不符合预期: {response_data}"); return "无法从LLM获取有效回答，响应格式不正确。"
    except requests.exceptions.Timeout: print("错误: 请求LLM API超时。"); return "请求语言模型超时，请稍后再试。"
    except requests.exceptions.RequestException as req_err:
        print(f"错误: LLM API 请求错误: {req_err}"); error_detail = "";
        if req_err.response is not None:
             try: error_detail = req_err.response.json()
             except json.JSONDecodeError: error_detail = req_err.response.text
        return f"请求语言模型API时发生错误: {req_err}. 详情: {error_detail}"
    except Exception as err: print(f"错误: 调用LLM API时发生其他错误: {err}"); print(traceback.format_exc()); return f"调用语言模型API时发生未知错误。"

def predict_question_type(question_text: str):
    """使用分类模型预测问题类型。"""
    if model_classification is None or tokenizer_classification is None: print("警告: 分类模型或分词器未加载。默认问题为相关类型 (1)。"); return 1
    print(f"正在对问题 '{question_text[:30]}...' 进行分类...")
    model_classification.eval()
    try:
        encoding = tokenizer_classification.encode_plus(question_text, add_special_tokens=True, max_length=64, truncation=True, padding='max_length', return_attention_mask=True, return_tensors='pt')
        input_ids = encoding['input_ids'].to(device); attention_mask = encoding['attention_mask'].to(device)
        with torch.no_grad():
            outputs = model_classification(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits; prediction = torch.argmax(logits, dim=-1).item()
        print(f"问题分类结果: {prediction}"); return prediction
    except Exception as e: print(f"错误: 问题分类时出错: {e}"); print(traceback.format_exc()); return 1
# ---------------------------------------------------

# --- 4. Flask API 端点定义 ---

def allowed_file(filename):
    """检查上传的文件扩展名是否在允许的集合中"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/upload_kb', methods=['POST'])
def handle_upload_kb():
    """
    【新增】API 端点：处理知识库文件上传。
    前端应发送包含名为 'knowledgeFile' 的文件的 multipart/form-data 请求。
    """
    # 检查请求中是否包含文件部分
    if 'knowledgeFile' not in request.files:
        print("错误: /upload_kb 请求中缺少 'knowledgeFile' 文件部分。")
        return jsonify({"status": "error", "message": "请求中未找到名为 'knowledgeFile' 的文件部分。"}), 400

    file = request.files['knowledgeFile']

    # 如果用户没有选择文件，浏览器可能会提交一个没有文件名的空部分
    if file.filename == '':
        print("错误: /upload_kb 请求中未选择文件。")
        return jsonify({"status": "error", "message": "未选择任何文件。"}), 400

    # 检查文件是否存在且扩展名是否允许
    if file and allowed_file(file.filename):
        # 使用 secure_filename 确保文件名安全，防止路径遍历等攻击
        filename = secure_filename(file.filename)
        # 构建文件在服务器上的完整保存路径
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        try:
            # 保存文件到服务器的 UPLOAD_FOLDER 目录
            file.save(save_path)
            print(f"文件 '{filename}' 已成功上传到 '{save_path}'")
            # 返回成功信息和保存后的文件名
            return jsonify({"status": "success", "message": f"文件 '{filename}' 上传成功。", "filename": filename}), 200
        except Exception as e:
            print(f"保存上传文件 '{filename}' 时出错: {e}")
            print(traceback.format_exc())
            return jsonify({"status": "error", "message": "保存上传文件时发生服务器错误。"}), 500
    else:
        # 文件类型不允许
        print(f"错误: /upload_kb 不允许的文件类型: '{file.filename}'")
        return jsonify({"status": "error", "message": "不允许的文件类型，请上传 .txt 文件。"}), 400

@app.route('/load_knowledge', methods=['POST'])
def handle_load_knowledge():
    """
    【修改】API 端点：处理加载已上传知识库的请求。
    前端应发送包含 'uploaded_filename' 的JSON。
    """
    global IS_KB_LOADED, CURRENT_KB_FILENAME

    # 重置状态
    IS_KB_LOADED = False
    CURRENT_KB_FILENAME = None
    global KB_CORPUS, KB_ARTICLE_MAP, KB_BM25, KB_BERT_EMBEDDINGS
    KB_CORPUS, KB_ARTICLE_MAP, KB_BM25, KB_BERT_EMBEDDINGS = [], {}, None, None
    print("API /load_knowledge: 收到请求，已重置知识库状态。")

    data = request.json
    if not data or 'uploaded_filename' not in data:
        print("错误: /load_knowledge 请求体缺少 'uploaded_filename'。")
        return jsonify({"status": "error", "message": "请求体中缺少 'uploaded_filename'。"}), 400

    filename = data['uploaded_filename']
    # 再次使用 secure_filename 处理来自请求的文件名，增加一层保险
    filename = secure_filename(filename)

    # 构建服务器上的文件完整路径
    kb_file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    print(f"API /load_knowledge: 尝试加载已上传的文件: '{kb_file_path}'")

    # 检查文件是否存在
    if not os.path.exists(kb_file_path) or not os.path.isfile(kb_file_path):
        print(f"错误: 之前上传的知识库文件 '{kb_file_path}' 未找到。")
        return jsonify({"status": "error", "message": f"指定的知识库文件 '{filename}' 未在服务器上找到。"}), 404 # 404 Not Found 更合适

    try:
        # 加载文件内容
        knowledge_base_articles = load_knowledge_base_from_file(kb_file_path)
        if knowledge_base_articles is None:
             return jsonify({"status": "error", "message": "无法从指定文件加载知识库文章内容。"}), 500

        # 预处理知识库
        if not preprocess_knowledge_base_for_flask(knowledge_base_articles):
            return jsonify({"status": "error", "message": "知识库预处理失败，请查看服务器日志。"}), 500

        # 更新状态
        IS_KB_LOADED = True
        CURRENT_KB_FILENAME = filename # 记录当前加载的文件名
        message = f"知识库 '{filename}' 加载并预处理成功，包含 {len(KB_CORPUS) if KB_CORPUS else 0} 个段落。"
        print(message)
        return jsonify({"status": "success", "message": message, "loaded_filename": filename}), 200
    except Exception as e:
        IS_KB_LOADED = False
        print(f"处理 /load_knowledge 请求时发生意外错误: {e}")
        print(traceback.format_exc())
        return jsonify({"status": "error", "message": f"加载知识库时发生服务器内部错误。"}), 500

@app.route('/ask', methods=['POST'])
def handle_ask():
    """
    API 端点：处理用户问答请求。
    返回包含 'answer' 和 'retrieved_docs' 的JSON。
    """
    # 检查知识库是否已加载
    if not IS_KB_LOADED:
        return jsonify({"answer": "知识库尚未加载，请先上传并加载知识库。", "retrieved_docs": []}), 400

    data = request.json
    if not data: return jsonify({"answer": "无效的请求体。", "retrieved_docs": []}), 400
    user_question = data.get('question')
    llm_api_key = data.get('llm_api_key')
    if not user_question: return jsonify({"answer": "请求体中缺少 'question'。", "retrieved_docs": []}), 400
    if not llm_api_key: return jsonify({"answer": "请求体中缺少 'llm_api_key'。", "retrieved_docs": []}), 400

    print(f"API /ask: 收到问题: '{user_question[:50]}...' 使用 API Key: '{llm_api_key[:7]}...'")
    final_answer = ""
    retrieved_docs_for_response = []

    try:
        # 1. 问题分类
        question_type = predict_question_type(user_question)
        print(f"问题分类结果: {question_type}")

        # 2. RAG 或 拒绝回答
        is_relevant_or_override = (question_type == 1) or \
                                  (question_type == 0 and ("工高班" in user_question or "实践团" in user_question or "工高" in user_question))

        if is_relevant_or_override:
            if question_type == 0: print("关键词覆盖触发，执行RAG流程...")
            else: print("问题相关，执行RAG流程...")

            # 执行检索
            retrieved_docs = retrieve_from_kb_flask(user_question)
            retrieved_docs_for_response = retrieved_docs # 保存以供返回

            # 准备LLM上下文并生成回答
            if not retrieved_docs:
                context_for_llm = "未从知识库中检索到与您问题直接相关的信息。"
                print("未检索到相关文档。")
                final_answer = generate_llm_answer(user_question, "没有特定的参考信息。", llm_api_key)
            else:
                context_for_llm = "\n\n".join([doc["paragraph"] for doc in retrieved_docs])
                print(f"为LLM检索到的上下文 (前200字符): {context_for_llm[:200]}...")
                final_answer = generate_llm_answer(user_question, context_for_llm, llm_api_key)
        else:
            print("问题不相关且无关键词覆盖，拒绝回答。")
            final_answer = "对不起，我只能回答与工高班相关的问题。请问你有其他关于工高班的问题吗？"
            retrieved_docs_for_response = []

    except Exception as e:
        print(f"处理 /ask 请求时发生意外错误: {e}")
        print(traceback.format_exc())
        final_answer = "处理您的问题时发生服务器内部错误。"
        # 返回错误和空文档列表
        return jsonify({"answer": final_answer, "retrieved_docs": []}), 500

    # 返回成功结果
    return jsonify({"answer": final_answer, "retrieved_docs": retrieved_docs_for_response}), 200

# --- 5. 运行 Flask 应用 ---
if __name__ == '__main__':
    # 检查核心模型是否加载成功
    models_loaded = True
    if not (tokenizer_retrieval and model_retrieval):
        print("错误：核心的检索BERT模型或分词器未能加载。")
        models_loaded = False
    # 可以选择性地检查分类模型
    if not (tokenizer_classification and model_classification):
        print("警告：分类模型或分词器未能加载，任务护栏功能将不可用或效果受限。")
        # models_loaded = False # 取决于是否强制要求分类模型

    if models_loaded:
         print("所有必要的模型组件似乎已加载或有处理机制。")
         print("启动Flask开发服务器...")
         # 运行在 0.0.0.0 表示可以从本地网络访问，端口为 5000
         app.run(host='0.0.0.0', port=5000, debug=True) # 生产环境应关闭 debug=True
    else:
         print("由于核心模型加载失败，Flask服务无法启动。")

