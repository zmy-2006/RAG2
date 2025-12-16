# app.py
# 导入所有必需的库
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
import traceback # 用于更详细的错误日志

# --- 1. Flask 应用初始化 ---
app = Flask(__name__)
CORS(app) # 允许来自网页前端的跨域请求

# --- 2. 全局变量和模型加载 (应用启动时执行一次) ---
print("正在初始化模型和设置...")
# 自动检测是否有可用的GPU (CUDA)，否则使用CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用的设备: {device}")

# 2.1 BERT 模型用于文本编码 (RAG检索)
tokenizer_retrieval = None
model_retrieval = None
try:
    print("正在加载用于检索的BERT模型 (bert-base-chinese)...")
    # 加载中文BERT的分词器和模型
    tokenizer_retrieval = BertTokenizer.from_pretrained('bert-base-chinese')
    model_retrieval = BertModel.from_pretrained('bert-base-chinese')
    model_retrieval.to(device) # 将模型移动到检测到的设备 (CPU或GPU)
    model_retrieval.eval() # 设置为评估模式 (关闭dropout等训练特有层)
    print("检索BERT模型加载成功。")
except Exception as e:
    print(f"加载检索BERT模型失败: {e}")
    # 考虑是否在此处退出程序，因为核心功能依赖此模型

# 2.2 BERT 模型用于问题分类 (任务护栏)
tokenizer_classification = None
model_classification = None
# 【重要】请将以下路径替换为您的实际文件路径
# 这是您保存的用于问题分类的分词器文件路径
TOKENIZER_CLASSIFICATION_PATH = '/Users/zhangmingyi/Desktop/RAG/F_3240105114_zhangmingyi/Task4/tokenizer.pkl'  # 【请替换为您自己的路径】
# 这是您保存的训练好的问题分类器模型文件路径
MODEL_CLASSIFICATION_PATH = '/Users/zhangmingyi/Desktop/RAG/F_3240105114_zhangmingyi/Task4/question_classifier_model3.pth' # 【请替换为您自己的路径】

try:
    print(f"正在从 '{TOKENIZER_CLASSIFICATION_PATH}' 加载分类器分词器...")
    if os.path.exists(TOKENIZER_CLASSIFICATION_PATH):
        # 使用 joblib 加载之前保存的分词器对象
        tokenizer_classification = joblib.load(TOKENIZER_CLASSIFICATION_PATH)
        print("分类器分词器加载成功。")
    else:
        print(f"错误: 分类器分词器文件未找到于 '{TOKENIZER_CLASSIFICATION_PATH}'")

    print(f"正在从 '{MODEL_CLASSIFICATION_PATH}' 加载分类器模型...")
    # 只有在分词器和模型文件都存在时才加载模型
    if os.path.exists(MODEL_CLASSIFICATION_PATH) and tokenizer_classification is not None:
        # 【重要】确保这里的模型名称与您的 .pth 文件匹配!
        # 如果 .pth 是基于 bert-base-uncased 训练的，请使用 'bert-base-uncased'
        model_classification_instance = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
        # 否则，如果基于中文模型训练，使用 'bert-base-chinese'
        # model_classification_instance = BertForSequenceClassification.from_pretrained('bert-base-chinese', num_labels=2)

        # 加载您训练好的模型权重。map_location=device 确保模型加载到正确的设备上。
        model_classification_instance.load_state_dict(torch.load(MODEL_CLASSIFICATION_PATH, map_location=device))
        model_classification_instance.to(device) # 移动模型到设备
        model_classification_instance.eval() # 设置为评估模式
        model_classification = model_classification_instance # 赋值给全局变量以便后续使用
        print("分类器模型加载成功。")
    elif not os.path.exists(MODEL_CLASSIFICATION_PATH):
        print(f"错误: 分类器模型文件未找到于 '{MODEL_CLASSIFICATION_PATH}'")
    elif tokenizer_classification is None:
        print("错误: 分类器分词器加载失败，因此分类器模型未加载。")

except Exception as e:
    print(f"加载分类模型或分词器时发生错误: {e}")
    print(traceback.format_exc()) # 打印详细的错误堆栈信息，方便调试

# 2.3 知识库数据 (这些变量将在 /load_knowledge 接口被调用时填充)
KB_CORPUS = [] # 存储所有知识库段落文本的列表
KB_ARTICLE_MAP = {} # 映射段落索引到其所属的原始文章文本
KB_BM25 = None # BM25 索引对象
KB_BERT_EMBEDDINGS = None # 存储所有段落BERT向量的Numpy数组
IS_KB_LOADED = False # 标记知识库是否已成功加载和预处理

# 2.4 LLM API 配置
# 用于生成最终回答的大语言模型API地址
GENERATE_API_URL = "https://api.zchat.tech/v1/chat/completions"

# --- 3. 辅助函数 (实现RAG的核心逻辑) ---

# load_knowledge_base_from_file, split_into_paragraphs, encode_text_for_retrieval,
# preprocess_knowledge_base_for_flask, generate_llm_answer, predict_question_type
# 函数保持与上一个版本 (v3) 一致，这里不再重复，以节省空间。
# 请确保您使用的是上一个回复中提供的这些函数的完整版本。

# ==============================================================================
#  【核心修改】修正 retrieve_from_kb_flask 函数以匹配原始逻辑
# ==============================================================================
def retrieve_from_kb_flask(question: str, top_n: int = 3):
    """
    从已加载和预处理的知识库中检索与问题最相关的top_n个段落。
    严格按照 BM25召回 top 10 -> BERT精排 top 10 -> 取最终 top n 的逻辑。
    """
    if not IS_KB_LOADED or KB_BM25 is None or KB_BERT_EMBEDDINGS is None or not KB_CORPUS:
        print("错误: 知识库未加载或预处理不完整，无法执行检索。")
        return []

    print(f"正在为问题 '{question[:30]}...' 执行BM25召回...")
    try:
        query_tokens = list(jieba.cut(question))
        if not query_tokens: query_tokens = [question]
        # 1. BM25 对整个语料库评分
        bm25_scores = KB_BM25.get_scores(query_tokens)
    except Exception as e:
        print(f"错误: BM25计算分数时出错: {e}")
        return []

    # 2. 获取BM25分数最高的10个候选段落的索引
    num_total_paragraphs = len(KB_CORPUS)
    num_bm25_candidates = min(10, num_total_paragraphs)
    if num_bm25_candidates <= 0:
        print("警告: 知识库中没有段落可供BM25召回。")
        return []
    # 获取分数最高的索引 (原始语料库中的索引)
    top_indices_bm25 = np.argsort(bm25_scores)[::-1][:num_bm25_candidates]
    print(f"BM25召回了 {len(top_indices_bm25)} 个候选段落索引: {top_indices_bm25}")

    print(f"正在进行BERT精排...")
    try:
        # 3. 对问题进行BERT编码
        query_embedding = encode_text_for_retrieval(question).reshape(1, -1)
    except Exception as e:
        print(f"错误: 对问题进行BERT编码时出错: {e}")
        return []

    # 4. 获取这10个候选段落的BERT嵌入
    # 确保索引有效
    valid_indices = [idx for idx in top_indices_bm25 if 0 <= idx < len(KB_BERT_EMBEDDINGS)]
    if not valid_indices:
         print("警告：BM25召回的索引无效或超出范围。")
         return []
    candidate_bert_embeddings = KB_BERT_EMBEDDINGS[valid_indices]

    if candidate_bert_embeddings.shape[0] == 0:
        print("警告: BM25召回的候选段落没有有效的BERT嵌入。")
        return []

    try:
        # 5. 计算问题与这10个候选段落的余弦相似度
        bert_similarity_scores = cosine_similarity(query_embedding, candidate_bert_embeddings)[0]
    except Exception as e:
        print(f"错误: 计算余弦相似度时出错: {e}")
        return []

    # 6. 将BM25选出的原始索引与对应的BERT分数配对，并按BERT分数排序
    # 注意：这里的 valid_indices 和 bert_similarity_scores 是一一对应的
    ranked_results_info = sorted(zip(valid_indices, bert_similarity_scores), key=lambda x: x[1], reverse=True)
    print(f"BERT精排后的候选 (索引, 分数): {[(idx, f'{score:.4f}') for idx, score in ranked_results_info]}")

    # 7. 提取最终结果，最多top_n个
    final_results = []
    for original_corpus_idx, score in ranked_results_info[:top_n]:
        # 使用排序后的索引从全局KB_CORPUS和KB_ARTICLE_MAP获取信息
        final_results.append({
            "paragraph": KB_CORPUS[original_corpus_idx],
            # "article": KB_ARTICLE_MAP.get(original_corpus_idx, "未知文章来源"), # 如果需要文章来源
            "score": float(score)
        })

    print(f"BERT精排完成，返回 {len(final_results)} 个结果。")
    return final_results
# ==============================================================================
#  【修改结束】
# ==============================================================================


# --- 4. Flask API 端点定义 ---

@app.route('/load_knowledge', methods=['POST'])
def handle_load_knowledge():
    """
    API 端点：处理加载知识库的请求。
    接收 POST 请求，请求体应为包含 'knowledge_file_path' 的 JSON。
    """
    global IS_KB_LOADED # 允许修改全局加载状态标志

    # 重置知识库状态，防止使用旧数据
    IS_KB_LOADED = False
    global KB_CORPUS, KB_ARTICLE_MAP, KB_BM25, KB_BERT_EMBEDDINGS
    KB_CORPUS, KB_ARTICLE_MAP, KB_BM25, KB_BERT_EMBEDDINGS = [], {}, None, None
    print("API /load_knowledge: 收到请求，已重置知识库状态。")

    # 解析请求体中的JSON数据
    data = request.json
    if not data or 'knowledge_file_path' not in data:
        print("错误: /load_knowledge 请求体缺少 'knowledge_file_path'。")
        return jsonify({"status": "error", "message": "请求体中缺少 'knowledge_file_path'。"}), 400

    kb_file_path = data['knowledge_file_path']
    print(f"API /load_knowledge: 收到加载请求，文件路径: '{kb_file_path}'")

    # 验证路径是否为有效字符串
    if not isinstance(kb_file_path, str) or not kb_file_path.strip():
        print(f"错误: 提供的路径 '{kb_file_path}' 无效。")
        return jsonify({"status": "error", "message": "提供的知识库文件路径无效。"}), 400

    # 检查文件是否存在且是一个文件
    if not os.path.exists(kb_file_path) or not os.path.isfile(kb_file_path):
        print(f"错误: 知识库文件 '{kb_file_path}' 不存在或不是一个文件。")
        return jsonify({"status": "error", "message": f"知识库文件路径 '{kb_file_path}' 无效或文件不存在。"}), 400

    try:
        # 加载知识库文件内容
        knowledge_base_articles = load_knowledge_base_from_file(kb_file_path)
        # 检查加载是否成功
        if knowledge_base_articles is None:
             return jsonify({"status": "error", "message": "无法从指定路径加载知识库文章内容。"}), 500

        # 预处理知识库 (分段、建索引、算向量)
        if not preprocess_knowledge_base_for_flask(knowledge_base_articles):
            # 如果预处理失败，函数内部会打印错误
            return jsonify({"status": "error", "message": "知识库预处理失败，请查看服务器日志获取详情。"}), 500

        # 如果一切顺利，更新加载状态标志
        IS_KB_LOADED = True
        message = f"知识库 '{os.path.basename(kb_file_path)}' 加载并预处理成功，包含 {len(KB_CORPUS) if KB_CORPUS else 0} 个段落。"
        print(message)
        # 返回成功响应给前端
        return jsonify({"status": "success", "message": message}), 200
    except Exception as e:
        # 捕获其他意外错误
        IS_KB_LOADED = False
        print(f"处理 /load_knowledge 请求时发生意外错误: {e}")
        print(traceback.format_exc())
        return jsonify({"status": "error", "message": f"加载知识库时发生服务器内部错误。"}), 500

@app.route('/ask', methods=['POST'])
def handle_ask():
    """
    API 端点：处理用户问答请求。
    接收 POST 请求，请求体应为包含 'question' 和 'llm_api_key' 的 JSON。
    返回包含 'answer' 和 'retrieved_docs' 的 JSON。
    """
    # 检查知识库是否已加载
    if not IS_KB_LOADED:
        return jsonify({"answer": "知识库尚未加载，请先加载知识库。", "retrieved_docs": []}), 400

    # 解析请求体
    data = request.json
    if not data:
        return jsonify({"answer": "无效的请求体。", "retrieved_docs": []}), 400

    user_question = data.get('question')
    llm_api_key = data.get('llm_api_key')

    # 验证必需参数是否存在
    if not user_question:
        return jsonify({"answer": "请求体中缺少 'question'。", "retrieved_docs": []}), 400
    if not llm_api_key:
        return jsonify({"answer": "请求体中缺少 'llm_api_key'。", "retrieved_docs": []}), 400

    print(f"API /ask: 收到问题: '{user_question[:50]}...' 使用 API Key: '{llm_api_key[:7]}...'")
    final_answer = ""
    retrieved_docs_for_response = [] # 初始化用于返回的检索文档列表

    try:
        # 1. 使用分类模型进行问题分类 (任务护栏)
        question_type = predict_question_type(user_question)
        print(f"问题分类结果: {question_type}")

        # 2. 根据分类结果执行 RAG 或拒绝回答
        # 检查是否相关 (类型1) 或者虽然不相关 (类型0) 但包含特定关键词
        is_relevant_or_override = (question_type == 1) or \
                                  (question_type == 0 and ("工高班" in user_question or "实践团" in user_question or "工高" in user_question))

        if is_relevant_or_override:
            if question_type == 0: print("关键词覆盖触发，执行RAG流程...")
            else: print("问题相关，执行RAG流程...")

            # 【使用修正后的检索函数】
            retrieved_docs = retrieve_from_kb_flask(user_question)
            retrieved_docs_for_response = retrieved_docs # 保存检索结果以返回给前端

            # 构建用于LLM的上下文
            if not retrieved_docs:
                context_for_llm = "未从知识库中检索到与您问题直接相关的信息。"
                print("未检索到相关文档。")
                # 即使没有检索到内容，也尝试让LLM回答（可能基于其通用知识）
                final_answer = generate_llm_answer(user_question, "没有特定的参考信息。", llm_api_key)
            else:
                # 将检索到的段落拼接成上下文字符串
                context_for_llm = "\n\n".join([doc["paragraph"] for doc in retrieved_docs])
                print(f"为LLM检索到的上下文 (前200字符): {context_for_llm[:200]}...")
                # 调用LLM生成最终答案
                final_answer = generate_llm_answer(user_question, context_for_llm, llm_api_key)

        else: # 问题不相关且无关键词覆盖
            print("问题不相关且无关键词覆盖，拒绝回答。")
            final_answer = "对不起，我只能回答与工高班相关的问题。请问你有其他关于工高班的问题吗？"
            retrieved_docs_for_response = [] # 明确不返回检索文档

    except Exception as e:
        # 捕获处理过程中的任何意外错误
        print(f"处理 /ask 请求时发生意外错误: {e}")
        print(traceback.format_exc())
        final_answer = "处理您的问题时发生服务器内部错误。"
        # 返回错误信息和空文档列表
        return jsonify({"answer": final_answer, "retrieved_docs": []}), 500

    # 成功处理后，返回最终答案和检索到的文档列表
    return jsonify({"answer": final_answer, "retrieved_docs": retrieved_docs_for_response}), 200

# --- 5. 运行 Flask 应用 ---
if __name__ == '__main__':
    # 检查核心的检索模型是否加载成功，如果失败则服务无法运行
    if not (tokenizer_retrieval and model_retrieval):
        print("错误：核心的检索BERT模型或分词器未能加载。Flask服务无法启动。")
    # 检查分类模型，如果失败则打印警告但仍尝试启动服务
    elif not (tokenizer_classification and model_classification):
        print("警告：分类模型或分词器未能加载，任务护栏功能将不可用或效果受限。")
        print("启动Flask开发服务器...")
        # 即使分类模型失败也尝试启动服务，端口号可以根据需要修改
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        # 所有模型都加载成功
        print("所有必要的模型组件似乎已加载。")
        print("启动Flask开发服务器...")
        # host='0.0.0.0' 允许从局域网其他设备访问
        # debug=True 开启调试模式，方便开发，生产环境应设为 False
        app.run(host='0.0.0.0', port=5000, debug=True)

