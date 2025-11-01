# Scripts

This directory contains shell scripts for running evaluations and other tasks.

## Available Scripts

### `run_parallel_test.sh` ⚡ (Recommended for Quick Testing)
Run all 4 evaluation methods **in parallel** for fast testing.

**Usage:**
```bash
# Quick test (5 examples, ~7 seconds)
./scripts/run_parallel_test.sh 5

# Small test (20 examples, ~30 seconds)
./scripts/run_parallel_test.sh 20

# Medium test (50 examples, default)
./scripts/run_parallel_test.sh
```

**Features:**
- ⚡ ~4× faster than sequential (all methods run simultaneously)
- 📊 Nice formatted results table
- 📝 Individual logs for each method
- ✅ Perfect for development and debugging

**Output:**
- `evaluation_results_parallel.json` (combined)
- `results_*.json` (individual method results)
- `logs/parallel_test_XXXX/*.log` (individual logs)

---

### `run_all_tests.sh` (Sequential Execution)
Run all 4 evaluation methods **sequentially** (one after another).

**Usage:**
```bash
# Full evaluation (all test examples)
./scripts/run_all_tests.sh

# Quick evaluation (limited examples)
./scripts/run_all_tests.sh 50
```

**What it does:**
1. Evaluates zero-shot base model
2. Evaluates zero-shot chat model
3. Evaluates ICM (if demonstrations file exists)
4. Evaluates golden supervision
5. Combines results into summary JSON

**Output:**
- `results_zero_shot_base.json`
- `results_zero_shot_chat.json`
- `results_icm.json` (if demonstrations available)
- `results_golden_supervision.json`
- `evaluation_results_combined.json` (summary)

---

### `create_demo_demonstrations.py`
Create a demo ICM demonstrations file for testing.

**Usage:**
```bash
python3 scripts/create_demo_demonstrations.py
```

Creates `icm_demonstrations.json` with 8 training examples.

## Comparison

| Feature | Parallel | Sequential |
|---------|----------|-----------|
| Speed (5 examples) | ~7 seconds | ~28 seconds |
| Speed (20 examples) | ~30 seconds | ~2 minutes |
| Best for | Testing, debugging | Production runs |
| Resource usage | 4× CPU/memory | Minimal |
