import os
from transformers import BertTokenizer, BertModel

# 定义您想要保存模型和分词器的路径
# 这应该与您在 app.py 中引用的路径一致
save_directory = os.path.join("models", "bert-base-chinese")

# 确保目标目录存在
if not os.path.exists(save_directory):
    os.makedirs(save_directory)
    print(f"文件夹已创建: {save_directory}")
else:
    print(f"文件夹已存在: {save_directory}")

# 模型名称
model_name = 'bert-base-chinese'

try:
    # 1. 加载分词器并保存
    print(f"正在从 Hugging Face Hub 加载分词器: {model_name}...")
    tokenizer = BertTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(save_directory)
    print(f"分词器已成功保存到: {save_directory}")

    # 2. 加载模型并保存
    print(f"正在从 Hugging Face Hub 加载模型: {model_name}...")
    model = BertModel.from_pretrained(model_name)
    model.save_pretrained(save_directory)
    print(f"模型已成功保存到: {save_directory}")

    print("\nbert-base-chinese 模型和分词器已成功下载并保存到指定目录。")
    print(f"请检查 '{save_directory}' 文件夹中的内容。您应该会看到类似 config.json, pytorch_model.bin (或 model.safetensors), vocab.txt 等文件。")

except Exception as e:
    print(f"在下载或保存模型/分词器时发生错误: {e}")
    print("请检查您的网络连接，以及模型名称是否正确。")
    print("如果您在中国大陆，可能需要配置 Hugging Face 的镜像或使用代理。")