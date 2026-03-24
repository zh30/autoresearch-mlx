# MLX Autoresearch Program

This is an experiment to fine-tune LLMs for crypto market prediction using Apple Silicon MLX.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mlx-march24`). The branch `mlx/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b mlx/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README_MLX_TUTORIAL.md` — repository context and usage.
   - `train_mlx.py` — the file you modify. Model, LoRA, hyperparameters, training loop.
   - `prepare_crypto_data.py` — data preparation (do not modify for experiments).
4. **Verify data exists**: Check that `crypto_data.jsonl` exists. If not, run:
   ```
   /Users/henry/code/learn-mlx/mlx_env/bin/python3 prepare_crypto_data.py
   ```
5. **Initialize results_mlx.tsv**: Create `results_mlx.tsv` with just the header row:
   ```
   commit	val_loss	memory_gb	status	description
   ```
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on Apple Silicon Mac using MLX. The training script runs for a **fixed time budget of 5 minutes** (wall clock training time). You launch it simply as:
```
/Users/henry/code/learn-mlx/mlx_env/bin/python3 train_mlx.py > run.log 2>&1
```

**What you CAN do:**
- Modify `train_mlx.py` — this is the only file you edit. Everything is fair game: model choice, LoRA hyperparameters, learning rate, batch size, dataset path, etc.

**What you CANNOT do:**
- Modify `prepare_crypto_data.py`. It is read-only. It generates the training data.
- Modify the output format. The `val_loss:` line must be preserved for extraction.
- Install new packages or add dependencies. You can only use what's already installed.

**The goal is simple: get the lowest val_loss.**

Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything is fair game: change the model, change the LoRA settings, change the learning rate, change the data preprocessing, etc.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## Output Format

Once the script finishes it prints a summary like this:

```
val_loss:        0.295000
training_seconds: 299.5
total_seconds:   310.2
peak_memory_mb: 1818.0
total_steps:     800
model:           mlx-community/Qwen3.5-0.8B-8bit
lora_r:          16
lora_alpha:      16
```

You can extract the key metric from the log file:

```
grep "^val_loss:" run.log
```

## Logging Results

When an experiment is done, log it to `results_mlx.tsv` (tab-separated).

The TSV has a header row and 5 columns:

```
commit	val_loss	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_loss achieved (e.g. 0.295000)
3. peak memory in GB, round to .1f (e.g. 1.8)
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_loss	memory_gb	status	description
a1b2c3d	0.295000	1.8	keep	baseline
b2c3d4e	0.280000	1.8	keep	decrease LR to 5e-5
c3d4e5f	0.310000	1.8	discard	increase LoRA r to 32
d4e5f6g	0.000000	0.0	crash	OOM with 9B model
```

## The Experiment Loop

The experiment runs on a dedicated branch (e.g. `mlx/march24`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train_mlx.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `/Users/henry/code/learn-mlx/mlx_env/bin/python3 train_mlx.py > run.log 2>&1`
5. Read out the results: `grep "^val_loss:\|^peak_memory_mb:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix.
7. Record the results in the tsv (NOTE: do not commit the results_mlx.tsv file, leave it untracked by git)
8. If val_loss improved (lower), you "advance" the branch, keeping the git commit
9. If val_loss is equal or worse, you git reset back to where you started

**Timeout**: Each experiment should take ~5 minutes total (+ a few seconds for startup). If a run exceeds 10 minutes, kill it and treat it as a failure.

**Crashes**: If a run crashes (OOM, GPU error, etc.), use your judgment: If it's something dumb and easy to fix, fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status.

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human if you should continue. The loop runs until the human interrupts you.

## Experiment Ideas

Things to try:
- Change `MODEL_NAME` to different models (0.8B, 2B, 9B)
- Adjust `LORA_R` (8, 16, 32, 64)
- Adjust `LEARNING_RATE` (1e-5 to 1e-3)
- Change `GRADIENT_ACCUMULATION` (8, 16, 32, 64)
- Try different chat templates (qwen, llama-3, auto)
- Modify `MAX_SEQ_LENGTH` (512, 1024, 2048)
- Add more LoRA target modules
- Try different warmup ratios
