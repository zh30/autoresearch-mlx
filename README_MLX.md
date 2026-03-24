# MLX Fine-tuning with Autonomous Research Loop

本项目将 `autoresearch-mlx` 的自主研究循环框架与 `mlx-tune` 库结合，实现在 Apple Silicon Mac 上微调 MLX 模型。

## 硬件要求

- Apple Silicon Mac (M1/M2/M3/M4/M5)
- macOS 13.0+
- 8GB+ 统一内存（16GB+ 推荐）
- Python 3.9+

你的 Mac Studio M2 Max 64GB 完全满足运行 Qwen3.5-9B-MLX-4bit 的要求。

## 快速开始

### 1. 设置环境

```bash
# 激活包含 mlx-tune 的 Python 环境
source /Users/henry/code/learn-mlx/mlx_env/bin/activate

# 或直接使用该环境的 Python
/Users/henry/code/learn-mlx/mlx_env/bin/python3 train_mlx.py
```

### 2. 准备加密货币数据集

创建 `crypto_data.jsonl` 文件，格式如下：

```json
{"messages": [
    {"role": "system", "content": "You are an expert cryptocurrency market analyst."},
    {"role": "user", "content": "Analyze BTC trend: Price at $45,000, RSI at 68, volume high..."},
    {"role": "assistant", "content": "Based on technical analysis..."}
]}
{"messages": [
    {"role": "system", "content": "You are an expert cryptocurrency market analyst."},
    {"role": "user", "content": "预测 ETH 短期走势..."},
    {"role": "assistant", "content": "根据技术分析..."}
]}
```

### 3. 运行训练

```bash
/Users/henry/code/learn-mlx/mlx_env/bin/python3 train_mlx.py
```

## 核心参数调整

在 `train_mlx.py` 中修改：

```python
# 模型选择
MODEL_NAME = "mlx-community/Qwen3.5-9B-MLX-4bit"

# LoRA 配置
LORA_R = 16              # LoRA rank (越大越强, 也越慢)
LORA_ALPHA = 16          # LoRA alpha
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", 
                  "gate_proj", "up_proj", "down_proj"]

# 训练配置
TIME_BUDGET = 300        # 训练时间预算（秒）
DEVICE_BATCH_SIZE = 1     # 批次大小（MLX使用统一内存，保持较低）
GRADIENT_ACCUMULATION = 32  # 梯度累积步数
LEARNING_RATE = 1e-4     # 学习率
MAX_STEPS = 1000         # 最大步数（受 TIME_BUDGET 限制）
```

## 研究循环工作流

与原始 `autoresearch-mlx` 类似，但用于微调任务：

1. **编辑 `train_mlx.py`** - 修改超参数、模型配置等
2. **Git 提交**: `git add train_mlx.py && git commit`
3. **运行训练**: `/Users/henry/code/learn-mlx/mlx_env/bin/python3 train_mlx.py > run.log 2>&1`
4. **提取结果**: `grep "^val_loss:" run.log`
5. **记录到 `results_mlx.tsv`** - 格式: `commit\tval_loss\tstatus\tdescription`

### 研究循环示例

```bash
# 第一次运行 - baseline
git add train_mlx.py && git commit -m "baseline: Qwen3.5-9B with default LoRA"
/Users/henry/code/learn-mlx/mlx_env/bin/python3 train_mlx.py > run.log 2>&1
grep "^val_loss:" run.log  # 查看 val_loss: 0.823456

# 如果 loss 降低了，保持 commit；否则 git reset
```

## 输出格式

训练完成后会输出：

```
val_loss:        0.823456
training_seconds: 299.5
total_seconds:   310.2
peak_memory_mb:   45060.2
total_steps:      142
model:            mlx-community/Qwen3.5-9B-MLX-4bit
lora_r:           16
lora_alpha:       16
```

## 模型下载

首次运行会从 HuggingFace 下载模型。如遇限速：

```bash
# 设置 HuggingFace token（可提升下载速度）
export HF_TOKEN="your_token_here"

# 然后运行训练
/Users/henry/code/learn-mlx/mlx_env/bin/python3 train_mlx.py
```

## 与原始项目的区别

| 特性 | 原始 autoresearch-mlx | MLX 版本 |
|------|----------------------|----------|
| 硬件 | CUDA GPU | Apple Silicon |
| 任务 | 从零预训练 | 微调预训练模型 |
| 指标 | bits per byte (BPB) | training loss |
| 模型 | 自定义 GPT | 任何 HuggingFace MLX 模型 |
| 数据 | 固定文本 shard | 自定义 JSONL 数据集 |

## 支持的模型

任何 HuggingFace 上的 MLX 量化模型，例如：

- `mlx-community/Qwen3.5-9B-MLX-4bit` (9B, 4bit, **推荐**)
- `mlx-community/Qwen3.5-27B-4bit` (27B, 4bit, 需要更多内存)
- `mlx-community/Llama-3.2-1B-Instruct-4bit` (1B, 4bit, 测试用)
- `mlx-community/Qwen3.5-0.8B-8bit` (0.8B, 8bit, 最快)

## 故障排除

### 模型加载慢/失败

```bash
# 检查 HuggingFace 缓存
ls ~/.cache/huggingface/hub/

# 手动下载模型
git lfs install
git clone https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit
```

### 内存不足 (OOM)

```python
# 减小批次大小
DEVICE_BATCH_SIZE = 1

# 或使用更小的模型测试
MODEL_NAME = "mlx-community/Qwen3.5-0.8B-8bit"
```

### 训练中断

训练脚本有 5 分钟超时保护。如需调整：

```python
TIME_BUDGET = 600  # 改为 10 分钟
```
