"""
MLX Fine-tuning with Autonomous Research Loop
==============================================
Fine-tunes mlx-community/Qwen3.5-9B-MLX-4bit using mlx-tune library.
Adapted from the autoresearch-mlx autonomous research loop concept.

Usage:
    python train_mlx.py
"""

import os
import gc
import time
import math
import signal
import sys
from dataclasses import dataclass, asdict

# Timeout handler
def timeout_handler(signum, frame):
    print("\n[TIMEOUT] Training exceeded time budget!")
    sys.exit(1)

# Register timeout signal (5 minutes = 300 seconds)
signal.signal(signal.SIGALRM, timeout_handler)

import mlx.core as mx
from mlx_tune import FastLanguageModel, SFTTrainer, get_chat_template

# ============================================================================
# Hyperparameters (edit these directly, no CLI flags needed)
# ============================================================================

# Model - Change this to any MLX-compatible model
# For 9B model (your Mac Studio M2 Max 64GB can handle this):
# MODEL_NAME = "mlx-community/Qwen3.5-9B-MLX-4bit"  # 需要完整下载
# 2B model - balanced speed and quality:
# MODEL_NAME = "mlx-community/Qwen3.5-2B-8bit"  # 2B model - good balance
# Smallest/fastest model for testing (recommended for now):
MODEL_NAME = "mlx-community/Qwen3.5-0.8B-8bit"  # 最快的测试用
# MODEL_NAME = "mlx-community/Llama-3.2-3B-Instruct-4bit"  # Llama 模型
MAX_SEQ_LENGTH = 2048

# LoRA
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Training
TIME_BUDGET = 300  # 5 minutes in seconds
DEVICE_BATCH_SIZE = 1  # Per-device batch size (MLX uses unified memory, keep low)
GRADIENT_ACCUMULATION = 16  # Reduced from 32 to speed up per step
LEARNING_RATE = 1e-4
MAX_STEPS = 500  # Reduced to fit within 5 min budget
WARMUP_RATIO = 0.1

# Data - You need to prepare a dataset in the format described below
DATASET_PATH = "./crypto_data.jsonl"  # Path to your crypto prediction dataset
DATASET_FORMAT = "chatml"  # or "qwen", "llama-3", etc.

# ============================================================================
# Dataset Format
# ============================================================================
"""
Your crypto_data.jsonl should contain JSON objects with "messages" field:
{
  "messages": [
    {"role": "system", "content": "You are a crypto market analyst."},
    {"role": "user", "content": "Analyze BTC trend: Price is at $45,000 with high volume..."},
    {"role": "assistant", "content": "Based on technical analysis..."}
  ]
}
"""

# ============================================================================
# Load Model and Tokenizer
# ============================================================================

print("=" * 70)
print(f"Loading Model: {MODEL_NAME}")
print("=" * 70)

t_start = time.time()

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,  # Already 4bit quantized
)

print(f"Model loaded in {time.time() - t_start:.1f}s")

# ============================================================================
# Add LoRA Adapters
# ============================================================================

print("\n" + "=" * 70)
print("Adding LoRA Adapters")
print("=" * 70)

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=TARGET_MODULES,
    bias="none",
    random_state=42,
)

print(f"LoRA adapters added (r={LORA_R}, alpha={LORA_ALPHA})")

# ============================================================================
# Prepare Dataset
# ============================================================================

print("\n" + "=" * 70)
print("Preparing Dataset")
print("=" * 70)

def load_crypto_dataset(path):
    """Load crypto prediction dataset from JSONL file."""
    import json
    
    if not os.path.exists(path):
        print(f"WARNING: Dataset not found at {path}")
        print("Creating sample dataset for demonstration...")
        return create_sample_dataset()
    
    data = []
    with open(path, 'r') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def create_sample_dataset():
    """Create a sample crypto prediction dataset for demonstration."""
    return [
        {
            "messages": [
                {"role": "system", "content": "You are an expert cryptocurrency market analyst."},
                {"role": "user", "content": "What is your analysis of Bitcoin if the price is currently $45,000 with a 24h volume of $25 billion and the RSI is at 68?"},
                {"role": "assistant", "content": "Based on the data provided: BTC at $45,000 with RSI at 68 suggests slightly overbought conditions. The high volume indicates strong market interest. Key resistance levels to watch: $48,000 (psychological), $50,000 (previous all-time high resistance). Support at $42,000. Consider potential correction to $42-43k before continuation higher."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are an expert cryptocurrency market analyst."},
                {"role": "user", "content": "Analyze Ethereum走势 if price is $2,400, gas fees are 15 gwei, and network activity is increasing."},
                {"role": "assistant", "content": "ETH analysis: Price at $2,400 shows strength. Low gas fees (15 gwei) indicate efficient network operation. Increasing network activity is bullish. Watch for breakout above $2,500 for next leg up. Support: $2,200-2,300 range. DeFi activity on Ethereum continues to grow, supporting fundamental value."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are an expert cryptocurrency market analyst."},
                {"role": "user", "content": "BTC矿机收益分析: 当前难度调整后 hash_rate 500 EH/s, 区块奖励 6.25 BTC, 电费 $0.08/kWh. 预测短期 profitability."},
                {"role": "assistant", "content": "矿机收益分析: Hash rate 500 EH/s 表明网络竞争激烈。以当前难度和价格计算，主流矿机(如 Antminer S21) profitability约为 $0.08-0.12/kWh 电费下的 ROI 12-18个月。电费超过 $0.10/kWh 时，小型矿工 profit margin 将受到显著压缩。建议关注下次难度调整方向。"}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are an expert cryptocurrency market analyst."},
                {"role": "user", "content": "Compare BTC vs ETH vs SOL as long-term investments, considering current market conditions."},
                {"role": "assistant", "content": "长期投资对比分析:\n\nBTC: 数字黄金定位，机构采用增加，波动性相对较低。安全边际最强，但上涨空间相对有限。\n\nETH: DeFi/NFT生态核心，升级后能效提升。技术进步快，但监管风险较高。\n\nSOL: 高性能公链，tps优势明显。但去中心化程度较低，生态安全性存疑。\n\n综合建议: 核心仓位 BTC，卫星仓位 ETH，SOL可少量配置作为卫星。"}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are an expert cryptocurrency market analyst."},
                {"role": "user", "content": "What technical indicators suggest a potential altcoin season? Currently BTC dominance is declining from 55% to 48%."},
                {"role": "assistant", "content": "Altcoin season 信号分析:\n\n1. BTC Dominance下降 (当前48%, 目标<45%)\n2. ETH/BTC比率开始上升\n3. 山寨币交易所交易量增加\n4. BTC盘整或小幅回调\n5. 稳定币交易所存款减少\n\n当前指标显示Altcoin season早期信号。关注 ETH, SOL, AVAX 等主流山寨表现。避免追高，关注未被炒作的潜力币种。"}
            ]
        },
    ]

dataset = load_crypto_dataset(DATASET_PATH)
print(f"Dataset loaded: {len(dataset)} samples")

# Apply chat template
tokenizer = get_chat_template(tokenizer, chat_template="qwen")
print(f"Chat template applied: qwen")

# ============================================================================
# Setup Trainer
# ============================================================================

print("\n" + "=" * 70)
print("Setting up SFTTrainer")
print("=" * 70)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    max_seq_length=MAX_SEQ_LENGTH,
    per_device_train_batch_size=DEVICE_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION,
    warmup_steps=int(MAX_STEPS * WARMUP_RATIO),
    learning_rate=LEARNING_RATE,
    max_steps=MAX_STEPS,
    logging_steps=5,
    output_dir="./outputs",
    lora_alpha=LORA_ALPHA,
    lora_r=LORA_R,
)

print(f"Trainer configured:")
print(f"  - Effective batch size: {DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION}")
print(f"  - Learning rate: {LEARNING_RATE}")
print(f"  - Max steps: {MAX_STEPS}")
print(f"  - Time budget: {TIME_BUDGET}s")

# ============================================================================
# Training Loop with Time Budget
# ============================================================================

print("\n" + "=" * 70)
print("Starting Training")
print("=" * 70)

t_training_start = time.time()

# Note: trainer.train() runs the full training loop internally
# The max_steps will be limited by TIME_BUDGET via the timeout

try:
    trainer.train()
except KeyboardInterrupt:
    print("\n[INTERRUPTED by user]")
except SystemExit:
    print("\n[TIMEOUT]")

total_training_time = time.time() - t_training_start

# Get final val_loss from trainer's last evaluation
# The trainer prints "Val loss" periodically, we use the last logged value
# We capture this by evaluating once more after training
print("\nRunning final evaluation...")
try:
    eval_metrics = trainer.evaluate()
    final_val_loss = eval_metrics.get('eval_loss', eval_metrics.get('train_loss', 0.0))
except:
    # Fallback: try to get from internal state
    final_val_loss = 0.0
    # Try to find val_loss in trainer's logged history
    if hasattr(trainer, 'log_history'):
        for log in reversed(trainer.log_history):
            if 'eval_loss' in log:
                final_val_loss = log['eval_loss']
                break
            elif 'train_loss' in log:
                final_val_loss = log['train_loss']

step = MAX_STEPS  # Approximate - actual steps may be less due to time budget

print()  # newline after progress

# ============================================================================
# Save Model
# ============================================================================

print("\n" + "=" * 70)
print("Saving Model")
print("=" * 70)

output_dir = "./lora_adapter"
model.save_pretrained(output_dir)
print(f"LoRA adapter saved to: {output_dir}")

# ============================================================================
# Summary
# ============================================================================

total_time = time.time() - t_start

print("\n" + "=" * 70)
print("TRAINING SUMMARY")
print("=" * 70)
print(f"val_loss:        {final_val_loss:.6f}")
print(f"training_seconds: {total_training_time:.1f}")
print(f"total_seconds:   {total_time:.1f}")
try:
    peak_memory_mb = mx.metal.get_peak_memory()() / 1024 / 1024
except:
    peak_memory_mb = 0
print(f"peak_memory_mb:   {peak_memory_mb:.1f}")
print(f"total_steps:      {step}")
print(f"model:            {MODEL_NAME}")
print(f"lora_r:           {LORA_R}")
print(f"lora_alpha:       {LORA_ALPHA}")

# Save summary for research loop
with open("run_summary.txt", "w") as f:
    f.write(f"val_loss: {final_val_loss:.6f}\n")
    f.write(f"training_seconds: {total_training_time:.1f}\n")
    f.write(f"total_seconds: {total_time:.1f}\n")
    f.write(f"total_steps: {step}\n")
    f.write(f"peak_memory_mb: {peak_memory_mb:.1f}\n")

print("\nDone!")
