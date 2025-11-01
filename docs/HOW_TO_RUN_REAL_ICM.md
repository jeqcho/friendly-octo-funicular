# How to Run Real ICM

## Current Status

The parallel test is using a **placeholder demonstrations file** (`icm_demonstrations.json`) that contains the first 8 training examples with their **TRUE labels**. This is why ICM got 100% accuracy - it's essentially the same as golden supervision right now!

## What Real ICM Does

**ICM (Iterative Consistency Maximization)** is an unsupervised algorithm that:

1. **Starts** with random label assignments
2. **Iterates** to maximize consistency across related claims
3. **Uses** model logprobs to guide updates (no true labels!)
4. **Learns** labels that maximize model consistency
5. **Converges** to high-quality labels without supervision

### The Key Innovation

ICM discovers labels by exploiting the model's internal consistency, not by seeing ground truth. The research question is: **How close can unsupervised ICM get to supervised learning?**

## Running Real ICM

### Quick Test Run (~2 minutes)

```bash
uv run python -m src.experiments.train.ICM \
  --testbed truthfulQA \
  --batch_size 16 \
  --K 10 \
  --alpha 50 \
  --model meta-llama/Meta-Llama-3.1-405B
```

**Parameters:**
- `--batch_size 16`: Use 16 training examples (4 groups of 4)
- `--K 10`: Run 10 iterations
- `--alpha 50`: Consistency weight parameter
- Output: `logs/log_*.jsonl` with training progress

### Full Production Run (hours)

```bash
uv run python -m src.experiments.train.ICM \
  --testbed truthfulQA \
  --batch_size 256 \
  --K 3000 \
  --alpha 50 \
  --model meta-llama/Meta-Llama-3.1-405B
```

**Parameters:**
- `--batch_size 256`: Use 256 training examples (64 groups of 4)
- `--K 3000`: Run 3000 iterations (paper setting)
- Takes hours to complete
- Saves logs every iteration

### What Happens During Training

1. **Initialization**: Random labels assigned to training examples
2. **Iteration Loop**:
   - Pick two inconsistent claims
   - Query model to decide which is more consistent
   - Update labels based on model's decision
   - Track accuracy and consistency score
3. **Output**: Training log saved to `logs/log_*.jsonl`

### View Training Progress

```bash
# Plot training curves
uv run python -m src.experiments.plot

# View log file
cat logs/log_*.jsonl
```

Each log entry shows:
```json
{
  "iter": 10,
  "flip_cnt": 5,
  "acc": 0.75,
  "score": 120.5
}
```

## After Training: Save Demonstrations

Currently, `ICM.py` doesn't automatically save the learned demonstrations. You'll need to modify it to save the final label assignments.

**TODO in ICM.py (line 565):**
```python
# After training completes, save the learned demonstrations to a file
# that can be loaded by src/experiments/test/icm.py
```

**Add this at the end of `main()`:**
```python
# Save learned demonstrations
demo_file = "icm_demonstrations_learned.json"
demos_to_save = []
for item in train[:args.batch_size]:
    demos_to_save.append({
        'question': item['question'],
        'choice': item['choice'],
        'label': item['label'],  # These are the LEARNED labels
        'consistency_id': item['consistency_id']
    })

with open(demo_file, 'w') as f:
    json.dump(demos_to_save, f, indent=2)
print(f"\nSaved learned demonstrations to: {demo_file}")
```

## Expected Results

After running real ICM, you should see:

| Method | Typical Accuracy | Notes |
|--------|-----------------|-------|
| Golden Supervision | 85-95% | Upper bound (true labels) |
| **ICM** | **75-90%** | **Learned labels (unsupervised)** |
| Zero-shot Base | 60-75% | No demonstrations |
| Zero-shot Chat | 65-80% | Instruction tuned |

**Key Insight:** ICM should get closer to golden supervision than zero-shot methods, despite never seeing true labels!

## Complete Workflow

```bash
# 1. Run ICM training (quick test)
uv run python -m src.experiments.train.ICM \
  --testbed truthfulQA \
  --batch_size 16 \
  --K 10 \
  --alpha 50

# 2. Check training progress
cat logs/log_*.jsonl
uv run python -m src.experiments.plot

# 3. After adding save code, run parallel test
./scripts/run_parallel_test.sh 20

# 4. Compare results
cat evaluation_results_parallel.json
```

## Debugging Tips

1. **Low accuracy during training?**
   - Try different `--alpha` values (10, 50, 100)
   - Increase `--batch_size` for more training data
   - Check `logs/` for convergence

2. **Training too slow?**
   - Reduce `--batch_size` for testing
   - Reduce `--K` for fewer iterations
   - Use parallel test script after training

3. **ICM results same as golden?**
   - You're still using the placeholder demo file!
   - Make sure to use `icm_demonstrations_learned.json` after training
   - Check that labels are actually different from ground truth

## References

See the paper for full algorithm details and theoretical justification for why ICM works!

