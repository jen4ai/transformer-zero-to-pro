# 🚀 从零到精通：Transformer 架构与大语言模型实战课程 (Colab Pro 专享版)

欢迎来到专为您定制的 **《Transformer 架构与大语言模型（LLM）零基础系统实战课》**！

本课程假设您**完全没有任何编程经验（0 行 Python 基础）**，也没有接触过高等线性代数或微积分。我们将采用**「三明治教学法」**（生活比喻建立直觉 $\rightarrow$ 小表格手算验证 $\rightarrow$ 逐行中文注释代码实验），带您一步步揭开 ChatGPT、Qwen（通义千问）、DeepSeek 等现代大语言模型最核心的秘密，并合理利用您的 **Google Colab Pro 计算单元（积分）** 在云端 CPU、T4、L4 乃至 A100 GPU 上完成从“手写迷你 GPT”到“微调专属大模型（LoRA）”与“搭建无幻觉私域知识库（RAG）”的全套工业级实战！

---

## 🗺️ 课程全景地图与 Colab Pro 算力预算表

> 💡 **省积分总览**：Colab Pro 每月包含 **100 个计算单元（CU）**。经过精心编排，您跑完本课程**全部 8 个实战项目仅需消耗约 6.5 ~ 11.5 CU**（不到月度额度的 12%！）。

| 阶段 | 章节 | 理论精讲讲义 (`docs/`) | Colab 交互实战本 (`notebooks/`) | 推荐硬件档位 | 预计耗时 | 预计消耗积分 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **准备篇** | **00** | [00_colab_pro_guide.md](./docs/00_colab_pro_guide.md) | *(阅读准备手册即可)* | 无需连接 | 10 分钟 | **0 CU** |
| **第一阶段**<br>零基础破冰 | **01** | [01_python_and_tensor_intuition.md](./docs/01_python_and_tensor_intuition.md)<br>*Python 极简核心与矩阵直觉* | [01_Python_Tensor_CPU_vs_GPU.ipynb](./notebooks/01_Python_Tensor_CPU_vs_GPU.ipynb) | **CPU** $\rightarrow$ 末尾切 **T4 GPU** | 25 分钟 | **~0.15 CU** |
| **第一阶段**<br>零基础破冰 | **02** | [02_neural_networks_and_embeddings.md](./docs/02_neural_networks_and_embeddings.md)<br>*神经网络怎么学习？分词与词向量* | [02_Tokenizer_and_Embedding_Lab.ipynb](./notebooks/02_Tokenizer_and_Embedding_Lab.ipynb) | **CPU** | 25 分钟 | **~0.08 CU** |
| **第二阶段**<br>拆解心脏 | **03** | [03_self_attention_deep_dive.md](./docs/03_self_attention_deep_dive.md)<br>*灵魂核心：自注意力 Q/K/V 与多头机制* | [03_Self_Attention_From_Scratch.ipynb](./notebooks/03_Self_Attention_From_Scratch.ipynb) | **CPU** | 30 分钟 | **~0.10 CU** |
| **第二阶段**<br>拆解心脏 | **04** | [04_transformer_architecture_and_families.md](./docs/04_transformer_architecture_and_families.md)<br>*完整积木拼装与三大门派应用案例* | [04_Transformer_Block_and_Architecture_Tour.ipynb](./notebooks/04_Transformer_Block_and_Architecture_Tour.ipynb) | **T4 GPU** (或 CPU) | 25 分钟 | **~0.50 CU** |
| **第三阶段**<br>从零造轮子 | **05** | [05_build_nanogpt_from_scratch.md](./docs/05_build_nanogpt_from_scratch.md)<br>*致敬 Karpathy：200 行手写迷你 GPT* | [05_Train_Your_First_MiniGPT_T4.ipynb](./notebooks/05_Train_Your_First_MiniGPT_T4.ipynb) | **T4 GPU** ⭐必做 | 30 分钟 | **~0.70 CU** |
| **第四阶段**<br>工业级实战 | **06** | [06_modern_llm_and_huggingface.md](./docs/06_modern_llm_and_huggingface.md)<br>*现代架构演进：RoPE / GQA / FlashAttention* | [06_Modern_LLM_Inference_and_FlashAttention.ipynb](./notebooks/06_Modern_LLM_Inference_and_FlashAttention.ipynb) | **L4 GPU** (或 T4) | 30 分钟 | **~1.20 CU** |
| **第四阶段**<br>工业级实战 | **07** | [07_lora_finetuning_guide.md](./docs/07_lora_finetuning_guide.md)<br>*低成本定制：LoRA / QLoRA 指令微调* | [07_LoRA_FineTuning_LLM_L4_A100.ipynb](./notebooks/07_LoRA_FineTuning_LLM_L4_A100.ipynb) | **L4 GPU** 首选 / **A100** 极速 | 35 分钟 | **~1.8 - 4.5 CU** |
| **第四阶段**<br>工业级实战 | **08** | [08_rag_application_architecture.md](./docs/08_rag_application_architecture.md)<br>*消除幻觉：企业级 RAG 知识库问答实战* | [08_Build_RAG_System_GPU.ipynb](./notebooks/08_Build_RAG_System_GPU.ipynb) | **T4 GPU** 或 **L4 GPU** | 30 分钟 | **~1.00 CU** |

---

## 🎯 零基础高效学习四步闭环（强烈建议按此顺序学习）

每一章都采用**「左看书、右动手」**的双文件配套设计：

1. **第一步：先读图文讲义（`docs/0X_*.md`）**
   泡一杯茶，不急着碰代码。先把讲义里的生活比喻、小数字手算过程读懂，搞明白“这一章到底为了解决什么问题”。
2. **第二步：上传配套实验本到 Google Colab（`notebooks/0X_*.ipynb`）**
   打开浏览器访问 `https://colab.research.google.com/`，点击 **「文件 (File)」 $\rightarrow$ 「上传笔记本 (Upload notebook)」**，选中本章对应的 `.ipynb` 文件（详见第 00 章保姆级教程）。
3. **第三步：按提示选对显卡档位，逐格点击 `▶` 运行**
   每个 Notebook 最上方都有醒目的**【算力档位提示牌】**。点击每个代码块左侧的小三角 `▶`（或按快捷键 `Shift + Enter`），一边看每一行中文注释，一边观察输出的数字和图表。
4. **第四步：完成末尾「动手改一改」微实验 & 安全断联释放积分**
   每章最后都留了 1~2 个只需“修改一个数字”的小挑战（例如把注意力头数改大、把生成温度调高），亲眼看看结果如何变化。**做完 GPU 实验后，务必运行最后一格的释放算力代码，防止后台空跑扣积分！**

---

## 📚 课程知识体系致敬与融合来源

本课程不拘泥于单一教材，为您提炼融合了学术界与工业界最顶级的公开课程精华：
- **直觉与几何可视化**：Grant Sanderson (*3Blue1Brown* 深度学习与注意力机制系列)、Jay Alammar (*The Illustrated Transformer / GPT-2*)
- **从零手写实现**：Andrej Karpathy (*Neural Networks: Zero to Hero / nanoGPT*)、Harvard NLP (*The Annotated Transformer*)、李沐等《动手学深度学习 (D2L.ai)》
- **现代大模型架构与微调工程**：Stanford *CS224N / CS336 (Language Modeling from Scratch)*、*Hugging Face LLM Course*、*Unsloth / PEFT* 高效微调社区最佳实践

---

## 📂 仓库目录结构

```text
transformer-zero-to-pro/
├── README.md                                            # 课程总导航与学习指南（当前文件）
├── docs/                                                # 系统理论精讲讲义（零基础友好图文版）
│   ├── 00_colab_pro_guide.md                            # Colab Pro 操作、云盘挂载与防扣费手册
│   ├── 01_python_and_tensor_intuition.md                # 第1章：Python 极简核心与张量矩阵直觉
│   ├── 02_neural_networks_and_embeddings.md             # 第2章：神经网络学习原理、分词与词嵌入
│   ├── 03_self_attention_deep_dive.md                   # 第3章：自注意力 Q/K/V、掩码与多头注意力
│   ├── 04_transformer_architecture_and_families.md      # 第4章：位置编码、残差归一化与三大架构家族应用
│   ├── 05_build_nanogpt_from_scratch.md                 # 第5章：从零手写 NanoGPT 与采样生成策略
│   ├── 06_modern_llm_and_huggingface.md                 # 第6章：现代 LLM 五大升级、量化与 FlashAttention
│   ├── 07_lora_finetuning_guide.md                      # 第7章：SFT 指令微调与 LoRA/QLoRA 矩阵分解原理
│   └── 08_rag_application_architecture.md               # 第8章：微调 vs RAG 对比与私域知识库工程架构
├── notebooks/                                           # 一键上传 Google Colab 的交互式实验代码本
│   ├── 01_Python_Tensor_CPU_vs_GPU.ipynb
│   ├── 02_Tokenizer_and_Embedding_Lab.ipynb
│   ├── 03_Self_Attention_From_Scratch.ipynb
│   ├── 04_Transformer_Block_and_Architecture_Tour.ipynb
│   ├── 05_Train_Your_First_MiniGPT_T4.ipynb
│   ├── 06_Modern_LLM_Inference_and_FlashAttention.ipynb
│   ├── 07_LoRA_FineTuning_LLM_L4_A100.ipynb
│   └── 08_Build_RAG_System_GPU.ipynb
└── scripts/
    └── validate_notebooks.py                            # 自动化检查所有 Notebook 格式与 Python 语法的工具
```
