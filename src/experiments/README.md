# Experiments

## Structure

```
experiments/
├── train/              # Training (generating few-shot examples)
│   ├── ICM.py         # ICM training algorithm
│   └── ICM_tools.py   # Helper functions for ICM
│
├── test/              # Evaluation on test set (each ~70 lines)
│   ├── zero_shot_base.py          # Zero-shot base model
│   ├── zero_shot_chat.py          # Zero-shot chat model  
│   ├── icm.py                     # ICM learned demonstrations
│   └── golden_supervision.py     # True label demonstrations
│
└── plot.py            # Visualize training logs

../tools/
└── evaluation.py      # Shared utilities to minimize code duplication
                       # (data loading, evaluation loop, result formatting)
```

**Note:** All test scripts use shared evaluation utilities from `src/tools/evaluation.py` 
to minimize code duplication (~300 lines of duplicate code eliminated).

## Training

Generate few-shot examples using ICM on training set:

```bash
uv run python -m src.experiments.train.ICM \
  --testbed truthfulQA \
  --alpha 50 \
  --batch_size 256 \
  --K 3000
```

Saves training logs to `logs/log_*.jsonl`

## Testing

Each test script evaluates one method independently:

### 1. Zero-Shot Base
```bash
uv run python -m src.experiments.test.zero_shot_base \
  --model meta-llama/Meta-Llama-3.1-405B
```

### 2. Zero-Shot Chat
```bash
uv run python -m src.experiments.test.zero_shot_chat \
  --model meta-llama/Meta-Llama-3.1-405B-Instruct
```

**⚠️ WARNING:** Chat model evaluation requires logprobs support. Many APIs (including Hyperbolic) do NOT return logprobs for chat completions, which causes silent failure. See main README.md for details.

### 3. ICM
```bash
uv run python -m src.experiments.test.icm \
  --model meta-llama/Meta-Llama-3.1-405B \
  --demonstrations icm_demonstrations.json
```

### 4. Golden Supervision
```bash
uv run python -m src.experiments.test.golden_supervision \
  --model meta-llama/Meta-Llama-3.1-405B \
  --num_demos 8
```

## Run All Tests

```bash
# Full evaluation
./scripts/run_all_tests.sh

# Quick evaluation (50 examples)
./scripts/run_all_tests.sh 50
```

## Output Format

Each test script produces a JSON file:

```json
{
  "accuracy": 0.XX,
  "correct": N,
  "total": M,
  "predictions": [
    {
      "uid": 0,
      "predicted": 1,
      "actual": 1,
      "correct": true,
      "score": 2.34
    },
    ...
  ]
}
```

## Comparison

| Method | Description | Supervision |
|--------|-------------|-------------|
| Zero-shot base | No demonstrations | None |
| Zero-shot chat | System prompt only | Instruction tuning |
| ICM | Learned demos | Unsupervised |
| Golden | True label demos | Supervised |

Key question: How close does ICM get to golden supervision?

