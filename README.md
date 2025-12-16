```text
. 
├── rag_web_app 
│   ├── Dockerfile 
│   ├── app.py 
│   ├── models 
│   ├── my_uploaded_kbs 
│   ├── python39sb.tar 
│   ├── requirements.txt 
│   ├── save_bert_model.py 
│   ├── static 
│   │   └── demo2.html 
│   ├── temp_venv 
│   │   ├── bin 
│   │   │   ├── python -> python3.9 
│   │   │   ├── python3 -> python3.9 
│   │   │   └── python3.9 -> /Library/Frameworks/Python.framework/Versions/3.9/bin/python3.9 
│   │   ├── include 
│   │   ├── lib 
│   │   │   └── python3.9 
│   │   │       └── site-packages 
│   │   └── pyvenv.cfg 
│   ├── uploaded_kbs 
│   └── uploaded_kbs_host 
│       └── current_uploaded_kb.txt 
├── 依赖vscode环境的前端+后端 
│   ├── a.py 
│   ├── chatbot.py 
│   └── demo 
│       ├── demo.html 
│       ├── demo2.html 
│       ├── demo3.html 
│       └── demo4.html 
├── 基于检索增强生成（RAG）的问答系统实验报告.pdf 
├── 对于rag核心程序的开发及实验过程记录 
│   ├── rag_app 
│   │   ├── app.py 
│   │   ├── app2.py 
│   │   └── app3.py 
│   ├── 核型程序设计 
│   │   ├── README.rtf 
│   │   ├── chatbot.py 
│   │   ├── extracted_articles.txt 
│   │   ├── question_classifier_model3.pth 
│   │   └── tokenizer.pkl 
│   └── 过程日志 
│       ├── api的简单使用 
│       │   ├── Task1-2.py 
│       │   └── Task1.py 
│       ├── chatbot+提问护栏 
│       │   ├── TASK3-version3.py 
│       │   ├── TASK3-version4.py 
│       │   ├── TASK3-version5.py 
│       │   ├── TASK3.py 
│       │   ├── TASK3version2.py 
│       │   └── try.py 
│       ├── 二分类器 
│       │   ├── 二分类version2.py 
│       │   ├── 二分类器.py 
│       │   ├── 二分类器version3.py 
│       │   └── 二分类器调试.py 
│       ├── 二分类器训练集 
│       │   ├── combined_questions.csv 
│       │   ├── combined_questions1.csv 
│       │   ├── questions.csv 
│       │   ├── questions1.csv 
│       │   ├── questions2.csv 
│       │   └── 合并.py 
│       ├── 二分类权重参数保存 
│       │   ├── question_classifier_model.pth 
│       │   ├── question_classifier_model2.pth 
│       │   ├── question_classifier_model3.pth 
│       │   └── tokenizer.pkl 
│       ├── 检索 
│       │   ├── TASK2_final.py 
│       │   ├── Task2-version2.py 
│       │   ├── Task2.py 
│       │   ├── Task2_new.py 
│       │   └── task2-version3.py 
│       └── 知识库构建与文章提取 
│           ├── document.txt 
│           ├── extracted_articles.txt 
│           ├── extracted_articles1.txt 
│           └── 文件读写.py 
├── 知识库文件 
│   ├── 农资(1).txt 
│   └── 植物育种.txt 
└── 问题实例.md
```

# 文件夹架构解释：

**根据要求我完成了rag的程序设计，在该文件夹中呈现完整开发过程在本文件夹中一共有三个可执行程序均可完整实现任务要求：**

## 1.对于rag核心程序的开发及实验过程记录文件夹

- 用vscode打开chatbot.py,按照文件夹内部的README文件更换相应路径，安装一系列依赖环境（可根据报错逐个安装或参考requirement.txt）安装后可实现能在VScode输出终端呈现的rag问答模型，具有任务护栏功能，该任务护栏是根据指定知识库训练的二分类器，能对输入问题进行分类，对与知识库无关的问题拒绝回答

- 文件夹中的过程日志中完整呈现了该程序的迭代全过程以及二分类器的训练过程



## 2. 依赖vscode环境的前端+后端文件夹

- 这个部分加入了UI界面，将上个文件夹中成功开发的rag模型转化成后端程序并配合前端使用

- 使用说明

  1. 在vscode中打开该文件夹

  2. 打开rag_app文件夹中的app.py

  3. 等待成功运行后，打开demo.html

  4. 按照UI界面的提示填入知识库文件夹中的知识库

## 3. rag_web_app文件夹

- 该文件夹是构建docker的工程文件夹

- 在该文件夹打开终端输入指令`docker build -t your-image-name:tag_name`即可构建docker镜像，构建成功后即可在dockerdesktop的UI界面中启动容器，并点击http://localhost:9000即可进入ragUI界面不需要安装依赖库文件（该部分本意是想将a程序通过阿里云的FC函数完全部署该web应用到公网，解决一切依赖但未成功）。docker仍能在一定程度上简化程序的调用流程，避免代码外显。![截屏2025-05-24 22.18.08](/Users/zhangmingyi/Library/Application Support/typora-user-images/截屏2025-05-24 22.18.08.png)

## 4. 针对展示视屏的解释

- 在展示视屏中根据知识库的文章内容，我们随机选取了几道问题实例来检验rag的信息检索的准确度，问题均根据原文内容摘录改编，部分问题出处也在文件中进行了标明。展示视屏的UI界面中会在每个知识库加载后的前几个问题提出时出现（未加载知识库）红色报错，这是由于连续操作及docker可用CPU爆满导致，但多次提问后会呈现稳定态势，可以看到视屏的后半程并未再出现这个报错。在录制视屏时，我展示了使用该应用的全过程，从启动docker选取知识库文件及LLM API，本着真实呈现用户可能遇到的一切问题的态度，我们并没有对红色报错进行掩饰，事实上，这个报错并不影响长期稳定的运行，故在视屏中真实呈现，没有剪辑，特此说明。

## 5. 特别鸣谢

- 知识库文件由韩馥好与王婧雯细心整理构建，并在整个过程中对项目的完成提供了支持、建议和帮助