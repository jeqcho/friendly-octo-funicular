# Parallel Testing Guide

## Quick Parallel Test

Run all 4 evaluation methods simultaneously for fast testing:

```bash
# Run with 5 examples (very fast, ~6 seconds)
./scripts/run_parallel_test.sh 5

# Run with 20 examples (quick test)
./scripts/run_parallel_test.sh 20

# Run with 50 examples (default if no arg)
./scripts/run_parallel_test.sh
```

## What Happens

The script runs these 4 methods **in parallel**:

1. **Zero-shot Base** - No demonstrations, base model
2. **Zero-shot Chat** - No demonstrations, chat model
3. **ICM** - Few-shot with learned demonstrations
4. **Golden Supervision** - Few-shot with true labels

All methods run simultaneously, so total time ≈ time of slowest method (not sum of all).

## Output

### Console Output
```
╔════════════════════════════════════════════════════════════════════════════╗
║                    PARALLEL EVALUATION TEST                                ║
╚════════════════════════════════════════════════════════════════════════════╝

Running all 4 methods in parallel with 5 test examples...

[11:39:01] Starting: zero_shot_base
[11:39:01] Starting: zero_shot_chat
[11:39:01] Starting: golden_supervision
[11:39:01] Starting: icm
[11:39:07] ✓ Completed: zero_shot_chat
[11:39:07] ✓ Completed: icm
[11:39:07] ✓ Completed: golden_supervision
[11:39:07] ✓ Completed: zero_shot_base

┌─────────────────────────────┬──────────┬─────────────┐
│ Method                      │ Accuracy │ Correct     │
├─────────────────────────────┼──────────┼─────────────┤
│ Golden Supervision          │ 100.00% │   5/  5    │
│ Icm                         │ 100.00% │   5/  5    │
│ Zero Shot Base              │  80.00% │   4/  5    │
│ Zero Shot Chat              │   0.00% │   0/  5    │
└─────────────────────────────┴──────────┴─────────────┘
```

### Files Created

1. **`evaluation_results_parallel.json`** - Combined results
2. **`results_zero_shot_base.json`** - Detailed base model results
3. **`results_zero_shot_chat.json`** - Detailed chat model results
4. **`results_icm.json`** - Detailed ICM results
5. **`results_golden_supervision.json`** - Detailed golden supervision results
6. **`logs/parallel_test_XXXX/*.log`** - Individual job logs

## Performance

**Sequential vs Parallel:**

| Method | Sequential | Parallel |
|--------|-----------|----------|
| 5 examples | ~24s (4×6s) | ~6s |
| 20 examples | ~2 min | ~30s |
| 50 examples | ~5 min | ~1.5 min |

**Speedup:** ~4× faster with parallelization!

## Notes

- **ICM Demonstrations:** If `icm_demonstrations.json` doesn't exist, that method is skipped
  - Create demo file: `python3 scripts/create_demo_demonstrations.py`
  - Or run ICM training first: `uv run python -m src.experiments.train.ICM --testbed truthfulQA --batch_size 16 --K 10`

- **Network Access:** Requires network access for API calls (Hyperbolic API)

- **Logs:** Each method logs to `logs/parallel_test_XXXX/{method}.log`
  - Check logs if any method fails
  - Use `tail -20 logs/parallel_test_XXXX/{method}.log` to see errors

## Comparison with Sequential Script

| Feature | `run_all_tests.sh` | `run_parallel_test.sh` |
|---------|-------------------|----------------------|
| Execution | Sequential | Parallel |
| Speed | ~N×time | ~1×time |
| Best for | Production runs | Quick testing |
| Resource usage | Low | 4× CPU/memory |

## Example Workflow

```bash
# 1. Quick sanity check (5 examples, ~6 seconds)
./scripts/run_parallel_test.sh 5

# 2. Verify all methods work (20 examples, ~30 seconds)
./scripts/run_parallel_test.sh 20

# 3. Full evaluation (sequential for production)
./scripts/run_all_tests.sh
```

