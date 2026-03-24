# MLX 加密货币预测模型微调 - 完整使用教程

> 本教程将帮助你使用 Mac Studio (M2 Max) 微调 AI 模型，用于加密货币价格预测分析。

## 目录

1. [前置知识：什么是微调？](#前置知识什么是微调)
2. [硬件和软件要求](#硬件和软件要求)
3. [使用流程概览](#使用流程概览)
4. [详细步骤](#详细步骤)
   - [步骤 1: 检查环境](#步骤-1-检查环境)
   - [步骤 2: 准备数据集](#步骤-2-准备数据集)
   - [步骤 3: 修改配置](#步骤-3-修改配置)
   - [步骤 4: 运行训练](#步骤-4-运行训练)
   - [步骤 5: 使用微调后的模型](#步骤-5-使用微调后的模型)
5. [常见问题](#常见问题)

---

## 前置知识：什么是微调？

### 普通 AI 模型 vs 微调后的 AI 模型

| | 普通 AI 模型 | 微调后的 AI 模型 |
|---|-------------|-----------------|
| **能力** | 通用的加密货币知识 | 针对你的专业领域优化 |
| **回答风格** | 泛泛而谈 | 专业、精准 |
| **例子** | "加密货币是一种数字资产..." | "基于当前 BTC/USD 走势分析..." |

### 类比说明

想象一个大学生：
- **预训练模型** = 刚毕业的大学生，学了很多基础知识，但不懂你的具体工作
- **微调** = 新员工入职培训，让他专门适应你的公司业务
- **LoRA 微调** = 快速培训，只教关键技能，不重新读大学

---

## 硬件和软件要求

### 硬件 (你的 Mac Studio)

```
✅ Apple M2 Max 芯片
✅ 64GB 统一内存
✅ 足够运行这个项目
```

### 软件

```
✅ macOS 13.0 或更高版本
✅ Python 3.9+ (已安装在 /Users/henry/code/learn-mlx/mlx_env/)
✅ mlx-tune 库 (已安装)
```

---

## 使用流程概览

```
┌─────────────────────────────────────────────────────────────┐
│                      完整使用流程                             │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. 准备加密货币数据集 (crypto_data.jsonl)                   │
│           ↓                                                  │
│  2. 修改 train_mlx.py 中的设置                              │
│           ↓                                                  │
│  3. 运行训练命令                                            │
│           ↓                                                  │
│  4. 等待 5 分钟训练完成                                     │
│           ↓                                                  │
│  5. 查看训练结果 (loss 值)                                  │
│           ↓                                                  │
│  6. 使用微调后的模型进行预测                                │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 详细步骤

### 步骤 1: 检查环境

打开终端，输入以下命令确认环境正常：

```bash
# 进入项目目录
cd /Users/henry/code/autoresearch-mlx

# 检查 Python 环境是否可用
/Users/henry/code/learn-mlx/mlx_env/bin/python3 --version

# 检查 mlx-tune 是否已安装
/Users/henry/code/learn-mlx/mlx_env/bin/python3 -c "from mlx_tune import FastLanguageModel; print('mlx-tune OK')"
```

如果看到 `mlx-tune OK`，说明环境正常。

---

### 步骤 2: 准备数据集

**数据集是什么？**

数据集就像一本"教材"，用来教 AI 什么是好的加密货币分析。

**方式一：使用自动生成工具（推荐新手）**

我们提供了一个自动生成加密货币分析数据集的工具：

```bash
# 生成默认数据集 (BTC, ETH, 6个币种)
/Users/henry/code/learn-mlx/mlx_env/bin/python3 prepare_crypto_data.py

# 指定币种
/Users/henry/code/learn-mlx/mlx_env/bin/python3 prepare_crypto_data.py --coins BTC ETH SOL

# 指定天数
/Users/henry/code/learn-mlx/mlx_env/bin/python3 prepare_crypto_data.py --days 60

# 组合使用
/Users/henry/code/learn-mlx/mlx_env/bin/python3 prepare_crypto_data.py --coins BTC ETH SOL AVAX DOT LINK --days 30
```

工具会自动生成专业质量的加密货币分析问答数据！

**方式二：手动准备数据集**

你的数据必须是 JSONL 格式（每行一个 JSON 对象），像这样：

```json
{"messages": [
    {"role": "system", "content": "你是一个专业的加密货币分析师。"},
    {"role": "user", "content": "分析一下 BTC 当前走势。价格是 $45,000，RSI 是 68，24小时交易量是 $250亿。"},
    {"role": "assistant", "content": "根据您提供的数据分析：\n\n1. RSI 68 处于偏高区域，表明市场可能超买\n2. 高交易量说明市场活跃\n3. 关键阻力位：$48,000（心理关口）、$50,000\n4. 支撑位：$42,000\n5. 建议：短期可能回调至 $42-43k，建议观望或轻仓"}
]}
```

**创建你的数据集文件：**

1. 创建一个新文件 `crypto_data.jsonl`：

```bash
cd /Users/henry/code/autoresearch-mlx
touch crypto_data.jsonl
```

2. 用文本编辑器打开它（或者用命令行）：

```bash
nano crypto_data.jsonl
```

3. 添加你的数据，每行一个 JSON 对象。例如：

```json
{"messages": [
    {"role": "system", "content": "你是一个专业的加密货币分析师。"},
    {"role": "user", "content": "BTC 现在 $45,000，RSI 68，你怎么看？"},
    {"role": "assistant", "content": "BTC 目前处于超买区域，短期内可能回调。建议关注 $48,000 阻力位。"}
]}
{"messages": [
    {"role": "system", "content": "你是一个专业的加密货币分析师。"},
    {"role": "user", "content": "ETH 现在 $2,400，gas fee 15 gwei，能买吗？"},
    {"role": "assistant", "content": "ETH 表现强劲，突破 $2,500 可期。Gas fee 低说明网络运行效率高。"}
]}
```

4. 保存退出（nano: Ctrl+O, Ctrl+X）

**数据集越多越好！** 建议至少 50-100 条数据。

---

### 步骤 3: 修改配置

用文本编辑器打开配置文件：

```bash
nano /Users/henry/code/autoresearch-mlx/train_mlx.py
```

**关键配置项（文件开头部分）：**

```python
# ============ 模型选择 ============
# 较小的模型，速度快但能力较弱（适合测试）
MODEL_NAME = "mlx-community/Qwen3.5-2B-8bit"

# 较大的模型，速度慢但能力更强（适合正式训练）
# MODEL_NAME = "mlx-community/Qwen3.5-9B-MLX-4bit"


# ============ LoRA 设置（微调参数） ============
LORA_R = 16              # 微调强度（越大越"学得多"，但也越慢）
LORA_ALPHA = 16          # LoRA 缩放因子（通常和 R 一样）


# ============ 训练设置 ============
TIME_BUDGET = 300        # 训练时间（秒），300秒=5分钟
DEVICE_BATCH_SIZE = 1    # 批次大小（保持 1 就行）
LEARNING_RATE = 1e-4     # 学习率（越大收敛越快，但也越不稳定）
MAX_STEPS = 1000         # 最大训练步数


# ============ 数据设置 ============
DATASET_PATH = "./crypto_data.jsonl"  # 你的数据集文件路径
```

**配置建议：**

| 场景 | 模型 | R 值 | 训练时间 |
|------|------|------|----------|
| 快速测试（5分钟） | Qwen3.5-2B-8bit | 8-16 | 5分钟 |
| 正式训练（30分钟） | Qwen3.5-9B-MLX-4bit | 16-32 | 30分钟 |
| 高质量训练（2小时） | Qwen3.5-9B-MLX-4bit | 32-64 | 2小时 |

---

### 步骤 4: 运行训练

**训练命令：**

```bash
cd /Users/henry/code/autoresearch-mlx

# 运行训练（使用 mlx 环境）
/Users/henry/code/learn-mlx/mlx_env/bin/python3 train_mlx.py
```

**你会看到类似这样的输出：**

```
======================================================================
Loading Model: mlx-community/Qwen3.5-2B-8bit
======================================================================
Model loaded in 4.3s

======================================================================
Adding LoRA Adapters
======================================================================
LoRA adapters added (r=16, alpha=16)

======================================================================
Preparing Dataset
======================================================================
Dataset loaded: 5 samples
Chat template applied: qwen

======================================================================
Setting up SFTTrainer
======================================================================
...
======================================================================
Starting Fine-Tuning
======================================================================
...
Iter 1: Val loss 2.594, ...
Iter 10: Train loss 0.858, ...
Iter 20: Train loss 0.192, ...
...
```

**关键指标解释：**

| 指标 | 含义 | 目标 |
|------|------|------|
| `Val loss` | 验证损失，越低越好 | 应该从 >2 降到 <0.5 |
| `Peak mem` | 内存使用 | < 50GB 正常 |
| `Tokens/sec` | 训练速度 | 越高越好 |

**等待 5 分钟后，训练完成！**

---

### 步骤 5: 使用微调后的模型

训练完成后，LoRA 适配器保存在 `outputs/adapters/` 目录。

**推理测试代码：**

```bash
/Users/henry/code/learn-mlx/mlx_env/bin/python3 -c "
from mlx_tune import FastLanguageModel, get_chat_template

# 加载模型
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name='mlx-community/Qwen3.5-2B-8bit',
    max_seq_length=2048,
    load_in_4bit=True,
)

# 加载 LoRA 适配器
model.load_adapter('./outputs/adapters')

# 切换到推理模式
FastLanguageModel.for_inference(model)

# 应用聊天模板
tokenizer = get_chat_template(tokenizer, chat_template='qwen')

# 问一个问题
question = 'BTC 价格 \$45,000，RSI 68，怎么看？'
response = model.generate(prompt=question, max_tokens=200, temperature=0.0)

print('问题:', question)
print('回答:', response)
"
```

---

## 常见问题

### Q1: 训练时内存不足 (OOM)

**解决方法：**
```python
# 减小批次大小
DEVICE_BATCH_SIZE = 1  # 已经是 1 了，保持

# 或使用更小的模型
MODEL_NAME = "mlx-community/Qwen3.5-0.8B-8bit"
```

### Q2: 模型下载太慢

**解决方法：**
1. 设置 HuggingFace token 加速：
```bash
export HF_TOKEN="your_token_here"
```

2. 或使用已缓存的小模型：
```python
MODEL_NAME = "mlx-community/Qwen3.5-0.8B-8bit"
```

### Q3: 训练 loss 不下降

**可能原因：**
- 学习率太高或太低
- 数据格式错误
- 数据太少

**解决方法：**
```python
# 调整学习率
LEARNING_RATE = 5e-5  # 尝试更小的学习率

# 或增加训练数据
# 建议至少 50 条数据
```

### Q4: 如何知道训练是否成功？

**成功的标志：**
- Val loss 从 >2 降到 <0.5
- 训练过程中 loss 持续下降
- 没有报错

**失败的症状：**
- Val loss 一直是 >2.5，不下降
- 报 OOM 错误
- 报其他 Python 错误

### Q5: 训练时间太长了？

```python
# 减少训练时间
TIME_BUDGET = 120  # 2 分钟

# 或减少最大步数
MAX_STEPS = 200
```

### Q6: 如何保存和分享模型？

LoRA 适配器位置：`outputs/adapters/adapters.safetensors`

要分享给他人使用，需要同时提供：
1. 原始模型名称：`mlx-community/Qwen3.5-2B-8bit`
2. LoRA 适配器文件：`outputs/adapters/` 整个目录

---

## 进阶技巧

### 1. 如何准备好的训练数据？

好的训练数据应该：
- 包含专业术语和分析逻辑
- 格式统一
- 至少 50-100 条
- 覆盖不同场景（牛市、熊市、横盘）

### 2. 如何评估模型质量？

训练完成后，用以下问题测试：

```python
test_questions = [
    "BTC 现在 \$50,000，RSI 70，24h 成交量放大 50%，怎么看？",
    "ETH 突破 \$3,000，DeFi 锁仓量创新高，能追吗？",
    "熊市来了，BTC 跌破 \$40,000，应该止损还是抄底？"
]
```

### 3. 如何进一步优化？

如果初步微调效果好，可以：
- 增加训练数据到 500+ 条
- 增加 LoRA R 值到 32 或 64
- 增加训练时间到 30 分钟以上
- 使用更大的模型 (9B)

---

## 总结

```
快速开始指南：
1. 准备数据集 → 运行 prepare_crypto_data.py 生成数据
2. 确认配置 → MODEL_NAME, DATASET_PATH
3. 运行训练 → /Users/henry/code/learn-mlx/mlx_env/bin/python3 train_mlx.py
4. 等待 5 分钟
5. 查看结果 → val_loss 应该 < 0.5
6. 使用模型 → 用 model.generate() 测试
```

## 数据准备工具详解

`prepare_crypto_data.py` 工具可以帮助你生成专业的加密货币分析训练数据：

```bash
# 查看帮助
/Users/henry/code/learn-mlx/mlx_env/bin/python3 prepare_crypto_data.py --help

# 预览数据（不保存）
/Users/henry/code/learn-mlx/mlx_env/bin/python3 prepare_crypto_data.py --preview

# 生成数据
/Users/henry/code/learn-mlx/mlx_env/bin/python3 prepare_crypto_data.py --coins BTC ETH SOL --days 30

# 输出文件：crypto_data.jsonl
```

**支持的币种：** BTC, ETH, SOL, BNB, XRP, ADA, DOGE, AVAX, DOT, LINK

**生成的数据包含：**
- 技术分析（RSI, SMA, EMA, MACD）
- 价格预测
- 支撑/阻力位分析
- 投资建议
- 交易策略

有任何问题随时问！
