# MLX Autoresearch Agents

## Setup

```bash
# Install dependencies
/Users/henry/code/learn-mlx/mlx_env/bin/pip install mlx-tune

# 初始化实验数据
/Users/henry/code/learn-mlx/mlx_env/bin/python3 prepare_crypto_data.py

# 运行单次实验
/Users/henry/code/learn-mlx/mlx_env/bin/python3 train_mlx.py > run.log 2>&1
```

## Architecture

Two-file repo for MLX:
- `train_mlx.py` — MLX model, LoRA fine-tuning, training loop. **Agent modifies this only**.
- `prepare_crypto_data.py` — Data preparation for crypto prediction tasks.
- `program_mlx.md` — Agent instructions for MLX experiments.

## Training

- Apple Silicon Mac (MLX), 5-minute wall-clock budget per run.
- Metric: **val_loss** (training loss, lower = better for fine-tuning).
- Results logged to `results_mlx.tsv` (untracked).
- Memory is a soft constraint; crashes on OOM are logged as "crash" status.

## Experiment Loop

1. Edit `train_mlx.py`
2. Commit: `git add train_mlx.py && git commit`
3. Run: `/Users/henry/code/learn-mlx/mlx_env/bin/python3 train_mlx.py > run.log 2>&1`
4. Extract results: `grep "^val_loss:" run.log`
5. Log to `results_mlx.tsv` with status: `keep` (improved), `discard` (worse), `crash`
6. If improved, keep the commit; otherwise `git reset`

## Key Differences from CUDA Version

| Aspect | CUDA (train.py) | MLX (train_mlx.py) |
|--------|-----------------|-------------------|
| Model | Custom GPT from scratch | Pre-trained + LoRA fine-tuning |
| Metric | val_bpb (bits per byte) | val_loss |
| Data | Shakespere text | Crypto Q&A JSONL |
| Optimizer | Muon + AdamW | MLX built-in |
| Task | Pretraining | Fine-tuning |

## Hyperparameters (train_mlx.py)

Key knobs:
- `MODEL_NAME` — HuggingFace model name (default: Qwen3.5-0.8B-8bit)
- `LORA_R` (16) — LoRA rank
- `LORA_ALPHA` (16) — LoRA alpha
- `LEARNING_RATE` (1e-4) — Learning rate
- `DEVICE_BATCH_SIZE` (1) — Per-device batch size
- `GRADIENT_ACCUMULATION` (32) — Gradient accumulation steps
- `TIME_BUDGET` (300) — Training time budget in seconds

## Output Format

```
val_loss:        0.295000
training_seconds: 299.5
total_seconds:   310.2
peak_memory_mb:  1818.0
total_steps:     800
model:           mlx-community/Qwen3.5-0.8B-8bit
lora_r:          16
lora_alpha:      16
```

Extract key metric:
```
grep "^val_loss:" run.log
```
