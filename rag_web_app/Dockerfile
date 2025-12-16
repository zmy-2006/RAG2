# Dockerfile for the RAG Web Application

# 1. 使用官方 Python 镜像作为基础
FROM python:3.9-slim-buster

# 2. 设置环境变量
ENV PYTHONUNBUFFERED=1
ENV FLASK_APP=app.py
ENV FLASK_ENV=production
# 可选：Hugging Face 镜像 (构建时下载模型用，如果网络好可以不用)
# ENV HF_ENDPOINT="https://hf-mirror.com"

# 3. 设置工作目录
WORKDIR /app

# 4. (可选) 系统依赖 (如果 pip install 编译失败，可能需要)
# RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

# 5. 复制依赖文件并安装 Python 依赖
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

# 6. 复制应用程序的其余部分到工作目录
# 这会复制 app.py, static/ 文件夹, models/ 文件夹等
COPY . .

# 7. 确保上传目录存在并设置适当权限
RUN mkdir -p uploaded_kbs && chmod -R 755 uploaded_kbs

# 8. 暴露端口 (文档作用，实际由CMD决定)
EXPOSE 9000

# 9. 定义容器启动时运行的命令 (CMD) - 使用 shell form
# FC_SERVER_PORT 会由函数计算平台设置 (通常为9000)
# 本地运行时，如果未设置 FC_SERVER_PORT，则默认为 9000
CMD exec gunicorn --bind "0.0.0.0:${FC_SERVER_PORT:-9000}" --workers 2 --timeout 300 --log-level info "app:app"