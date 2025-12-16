# app.py
import requests
import json
import torch
import os
import jieba
import numpy as np
from transformers import BertTokenizer, BertModel # BertForSequenceClassification 不再需要
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
# import joblib # 如果 tokenizer.pkl 不再使用，这个也可以移除
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import traceback

# --- 1. Flask 应用初始化 和 基本配置 ---
try:
    app = Flask(__name__, static_folder='static')
    CORS(app)
    print("Flask app instance created successfully.")
except Exception as e_flask_init:
    print(f"CRITICAL ERROR: Failed to initialize Flask app: {e_flask_init}")
    traceback.print_exc()
    raise RuntimeError("Flask app initialization failed, Gunicorn cannot start.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# MODELS_DIR 不再用于加载分类模型，但如果您的检索模型是本地的，则保留
# MODELS_DIR = os.path.join(BASE_DIR, 'models') 
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploaded_kbs')
ALLOWED_EXTENSIONS = {'txt'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])
# if not os.path.exists(MODELS_DIR): # 如果 MODELS_DIR 完全不用了，可以移除这个检查
#     os.makedirs(MODELS_DIR)
#     print(f"警告: 'models' 目录 '{MODELS_DIR}' 不存在，已自动创建。")


# --- 2. 全局变量和模型加载 ---
print("正在初始化模型和设置...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用的设备: {device}")

# 2.1 检索BERT模型 (从Hugging Face Hub加载)
tokenizer_retrieval = None
model_retrieval = None
try:
    print("正在加载用于检索的BERT模型 (来自 Hugging Face Hub 'bert-base-chinese')...")
    model_name_retrieval = "bert-base-chinese"
    tokenizer_retrieval = BertTokenizer.from_pretrained(model_name_retrieval)
    model_retrieval = BertModel.from_pretrained(model_name_retrieval)
    model_retrieval.to(device)
    model_retrieval.eval()
    print("检索BERT模型加载成功。")
except Exception as e_retrieval:
    print(f"CRITICAL ERROR: 加载检索BERT模型失败: {e_retrieval}")
    traceback.print_exc()

# 2.2 问题分类模型部分已移除

# 2.3 知识库数据
KB_CORPUS = []
KB_ARTICLE_MAP = {}
KB_BM25 = None
KB_BERT_EMBEDDINGS = None
IS_KB_LOADED = False

# 2.4 LLM API 配置
GENERATE_API_URL = "https://api.zchat.tech/v1/chat/completions"

# --- 3. 辅助函数 (与之前版本一致，除了移除分类相关) ---
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_knowledge_base_from_file(file_path: str):
    # (此函数与之前版本代码一致，此处省略以节省空间)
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
            print(f"警告: 在 '{file_path}' 中未找到有效文章。")
        else:
            print(f"从 '{file_path}' 加载了 {len(knowledge_base_articles)} 篇文章。")
        return knowledge_base_articles
    except FileNotFoundError:
        print(f"错误: 知识库文件 '{file_path}' 未找到。")
        return None
    except Exception as e:
        print(f"读取知识库文件 '{file_path}' 时发生错误: {e}")
        traceback.print_exc()
        return None

def split_into_paragraphs(text: str, max_length: int = 300):
    # (此函数与之前版本代码一致，此处省略)
    sentences = text.split("。")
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
    if current_paragraph_sentences:
        paragraphs.append("。".join(current_paragraph_sentences) + "。")
    return [p for p in paragraphs if p.strip() and p != "。"]


def encode_text_for_retrieval(text: str):
    # (此函数与之前版本代码一致，此处省略)
    if tokenizer_retrieval is None or model_retrieval is None:
        print("运行时错误：检索BERT模型或分词器未成功加载。")
        raise ValueError("检索BERT模型或分词器未成功加载，无法编码文本。")
    inputs = tokenizer_retrieval(text, return_tensors='pt', padding=True, truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model_retrieval(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1)
    return embeddings.squeeze().cpu().detach().numpy()

def preprocess_knowledge_base_for_flask(knowledge_base_articles: list):
    # (此函数与之前版本代码一致，此处省略)
    global KB_CORPUS, KB_ARTICLE_MAP, KB_BM25, KB_BERT_EMBEDDINGS, IS_KB_LOADED
    print("开始预处理知识库...")
    local_corpus = []
    local_article_map = {}
    local_bm25_corpus = []

    if not knowledge_base_articles:
        print("警告: 传入的知识库文章列表为空。")
        IS_KB_LOADED = False
        return False

    for article_idx, article_text in enumerate(knowledge_base_articles):
        if not isinstance(article_text, str) or not article_text.strip():
            print(f"跳过无效的文章数据 (索引: {article_idx})。")
            continue
        paragraphs = split_into_paragraphs(article_text)
        for para_text in paragraphs:
            if para_text.strip():
                local_corpus.append(para_text)
                local_article_map[len(local_corpus) - 1] = article_text
                local_bm25_corpus.append(list(jieba.cut(para_text)))
    
    if not local_corpus:
        print("错误: 未能从知识库文章中生成任何有效段落。")
        IS_KB_LOADED = False
        return False

    KB_CORPUS = local_corpus
    KB_ARTICLE_MAP = local_article_map
    
    try:
        print(f"正在为 {len(local_bm25_corpus)} 个段落构建BM25索引...")
        KB_BM25 = BM25Okapi(local_bm25_corpus)
        print("BM25索引构建完成。")
    except Exception as e:
        print(f"构建BM25索引失败: {e}")
        traceback.print_exc()
        IS_KB_LOADED = False
        return False

    try:
        print(f"正在为 {len(KB_CORPUS)} 个段落计算BERT嵌入...")
        if tokenizer_retrieval is None or model_retrieval is None:
            print("错误：检索模型未加载，无法计算BERT嵌入。")
            IS_KB_LOADED = False
            return False
        bert_embeddings_list = [encode_text_for_retrieval(p) for p in KB_CORPUS]
        KB_BERT_EMBEDDINGS = np.array(bert_embeddings_list)
        print(f"BERT嵌入计算完成，形状: {KB_BERT_EMBEDDINGS.shape if KB_BERT_EMBEDDINGS is not None else 'None'}")
    except Exception as e:
        print(f"计算BERT嵌入失败: {e}")
        traceback.print_exc()
        IS_KB_LOADED = False
        return False
        
    print("知识库预处理完成。")
    return True

def retrieve_from_kb_flask(question: str, top_n: int = 3):
    # (此函数与之前版本代码一致，此处省略)
    if not IS_KB_LOADED or KB_BM25 is None or KB_BERT_EMBEDDINGS is None or not KB_CORPUS:
        print("错误: 知识库未加载或预处理不完整，无法执行检索。")
        return []
    
    print(f"正在为问题 '{question[:30]}...' 执行BM25召回...")
    query_tokens = list(jieba.cut(question))
    bm25_scores = KB_BM25.get_scores(query_tokens)
    
    num_bm25_candidates = min(10, len(KB_CORPUS))
    if num_bm25_candidates == 0:
        print("警告: 知识库中没有段落可供BM25召回。")
        return []
    top_indices_bm25 = np.argsort(bm25_scores)[::-1][:num_bm25_candidates]

    if len(top_indices_bm25) == 0:
        print("警告: BM25未能召回任何候选段落。")
        return []

    print(f"BM25召回了 {len(top_indices_bm25)} 个候选段落。正在进行BERT精排...")
    try:
        query_embedding = encode_text_for_retrieval(question).reshape(1, -1)
    except ValueError as ve:
        print(f"检索时编码问题失败: {ve}")
        return []

    candidate_bert_embeddings = KB_BERT_EMBEDDINGS[top_indices_bm25]
    if candidate_bert_embeddings.shape[0] == 0:
        print("警告: BM25召回的候选段落没有有效的BERT嵌入。")
        return []

    bert_similarity_scores = cosine_similarity(query_embedding, candidate_bert_embeddings)[0]
    ranked_results_info = sorted(zip(top_indices_bm25, bert_similarity_scores), key=lambda x: x[1], reverse=True)
    
    final_results = []
    for original_corpus_idx, score in ranked_results_info[:top_n]:
        final_results.append({
            "paragraph": KB_CORPUS[original_corpus_idx],
            "article": KB_ARTICLE_MAP.get(original_corpus_idx, "未知文章来源"),
            "score": float(score)
        })
    print(f"BERT精排完成，返回 {len(final_results)} 个结果。")
    return final_results

def generate_llm_answer(question: str, retrieved_content_str: str, llm_api_key: str):
    # (此函数与之前版本代码一致，此处省略)
    if not llm_api_key:
        print("错误: LLM API密钥未提供。")
        return "错误：LLM API密钥是必需的，但未提供。"

    print(f"正在使用API密钥 '{llm_api_key[:7]}...' 调用LLM API...")
    dynamic_headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {llm_api_key}"
    }
    payload = {
        "model": "gpt-3.5-turbo",
        "messages": [
            {"role": "system", "content": "你是一个基于知识库的问答助手。请根据用户的问题和提供的参考信息来回答。如果参考信息不足以回答，请说明你无法根据现有信息回答。"},
            {"role": "user", "content": f"问题：{question}\n\n参考信息：\n{retrieved_content_str}"}
        ],
        "temperature": 0.7
    }
    try:
        response = requests.post(GENERATE_API_URL, headers=dynamic_headers, data=json.dumps(payload), timeout=45)
        response.raise_for_status()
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
        print(f"错误: LLM API HTTP错误: {http_err} - 响应内容: {response.text if response else 'No response object'}")
        return f"请求语言模型API时发生HTTP错误: {http_err}"
    except Exception as err:
        print(f"错误: 调用LLM API时发生其他错误: {err}")
        traceback.print_exc()
        return f"调用语言模型API时发生未知错误: {err}"

# predict_question_type 函数已移除

# --- 4. Flask API 端点定义 ---
@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'demo2.html')

@app.route('/load_knowledge', methods=['POST'])
def handle_load_knowledge_route():
    # (此端点与上一版给您的代码一致，此处省略)
    global IS_KB_LOADED, KB_CORPUS, KB_ARTICLE_MAP, KB_BM25, KB_BERT_EMBEDDINGS

    if 'knowledge_file' not in request.files:
        return jsonify({"status": "error", "message": "请求中未找到 'knowledge_file' 部分。"}), 400
    
    file = request.files['knowledge_file']

    if file.filename == '':
        return jsonify({"status": "error", "message": "未选择文件。"}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        temp_kb_path = os.path.join(app.config['UPLOAD_FOLDER'], "current_uploaded_kb.txt")
        
        try:
            KB_CORPUS = [] 
            KB_ARTICLE_MAP = {}
            KB_BM25 = None
            KB_BERT_EMBEDDINGS = None
            IS_KB_LOADED = False

            file.save(temp_kb_path)
            print(f"API /load_knowledge: 文件 '{filename}' 已上传并保存到 '{temp_kb_path}'")

            knowledge_base_articles = load_knowledge_base_from_file(temp_kb_path)
            if knowledge_base_articles is None: 
                 return jsonify({"status": "error", "message": "无法从上传的文件中加载知识库文章内容。"}), 500

            if not preprocess_knowledge_base_for_flask(knowledge_base_articles):
                return jsonify({"status": "error", "message": "知识库预处理失败，请查看服务器日志获取详情。"}), 500
                
            IS_KB_LOADED = True
            message = f"知识库 '{filename}' 上传并预处理成功，包含 {len(KB_CORPUS) if KB_CORPUS else 0} 个段落。"
            print(message)
            return jsonify({"status": "success", "message": message}), 200

        except Exception as e:
            IS_KB_LOADED = False
            print(f"处理上传文件并加载知识库时发生意外错误: {e}")
            traceback.print_exc()
            return jsonify({"status": "error", "message": f"加载知识库时发生服务器内部错误: {str(e)}"}), 500
    else:
        return jsonify({"status": "error", "message": "不允许的文件类型。请上传 .txt 文件。"}), 400


@app.route('/ask', methods=['POST'])
def handle_ask():
    # 仅检查检索模型是否加载
    if not (tokenizer_retrieval and model_retrieval):
        print("CRITICAL: /ask 接口被调用，但检索模型未加载。")
        return jsonify({"answer": "核心检索模型未能加载，服务无法处理请求。请检查服务器日志。", "retrieved_docs": []}), 503

    if not IS_KB_LOADED:
        return jsonify({"answer": "知识库尚未加载，请先上传并加载知识库文件。", "retrieved_docs": []}), 400

    data = request.json
    if not data:
        return jsonify({"answer": "无效的请求体。", "retrieved_docs": []}), 400

    user_question = data.get('question')
    llm_api_key = data.get('llm_api_key')

    if not user_question:
        return jsonify({"answer": "请求体中缺少 'question'。", "retrieved_docs": []}), 400
    if not llm_api_key:
        return jsonify({"answer": "请求体中缺少 'llm_api_key'。", "retrieved_docs": []}), 400


    print(f"API /ask: 收到问题: '{user_question[:50]}...' (不再进行问题分类)")
    final_answer = ""
    retrieved_docs_for_response = []

    try:
        # 直接执行 RAG 流程
        print("正在执行RAG流程...")
        
        retrieved_docs = retrieve_from_kb_flask(user_question)
        retrieved_docs_for_response = retrieved_docs # 总是填充，即使为空

        if not retrieved_docs:
            print("未检索到相关文档。将仅使用问题与LLM交互。")
            final_answer = generate_llm_answer(user_question, "没有特定的参考信息。", llm_api_key)
        else:
            context_for_llm = "\n\n".join([doc["paragraph"] for doc in retrieved_docs])
            print(f"为LLM检索到的上下文 (前200字符): {context_for_llm[:200]}...")
            final_answer = generate_llm_answer(user_question, context_for_llm, llm_api_key)

    except ValueError as ve: 
        print(f"处理 /ask 请求时发生值错误 (可能是模型未加载): {ve}")
        traceback.print_exc()
        final_answer = "处理您的问题时发生配置错误，可能是模型未能正确加载。"
        return jsonify({"answer": final_answer, "retrieved_docs": []}), 500
    except Exception as e:
        print(f"处理 /ask 请求时发生意外错误: {e}")
        traceback.print_exc()
        final_answer = "处理您的问题时发生服务器内部错误。"
        return jsonify({"answer": final_answer, "retrieved_docs": []}), 500

    return jsonify({"answer": final_answer, "retrieved_docs": retrieved_docs_for_response}), 200

# --- 5. 运行 Flask 应用 (本地开发用) ---
# if __name__ == '__main__':
#     models_ready = True
#     if not (tokenizer_retrieval and model_retrieval):
#         print("启动检查警告：核心的检索BERT模型或分词器未能加载。")
#         models_ready = False
#     if not models_ready:
#         print("一个或多个模型未能加载，服务可能无法正常工作。请检查上面的日志。")
    
#     print("启动Flask开发服务器 (host=0.0.0.0, port=5000)...")
#     app.run(host='0.0.0.0', port=5000, debug=False)