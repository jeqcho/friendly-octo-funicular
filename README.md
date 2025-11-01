# Unsupervised Elicitation of Language Models

We replicate the results with LLaMa-3.1-405B models.

## Results on TruthfulQA

<p align="center">
  <img width="80%" src="figures/truthfulqa_results.png">
</p>

| Method | Accuracy |
|--------|----------|
| Zero-shot (Base) | 68% |
| Zero-shot (Chat) | 81% |
| **ICM (Unsupervised - Ours)** | **82%** |
| Golden Supervision | 84% |

---

## Replication

### Prerequisites
- Python 3.8+
- [uv](https://github.com/astral-sh/uv) package manager

### Setup

1. **Install dependencies**:
```bash
uv sync
```

2. **Configure API access**:

Create a `SECRETS` file at the repository root:
```
API_KEY=your_hyperbolic_api_key_here
```

> **Note**: This codebase requires an API that supports logprobs for base models. We use [Hyperbolic](https://hyperbolic.xyz) for Llama model access.

### Run Experiments

```bash
# Run all experiments and generate plot
# Note: ICM training takes ~30 minutes (batch_size=32, K=64 iterations)
uv run python run_experiments.py all
```

This will:
1. Run zero-shot base model evaluation
2. Run zero-shot chat model evaluation
3. Train ICM to learn demonstrations (unsupervised)
4. Evaluate ICM with learned demonstrations
5. Run golden supervision (supervised upper bound)
6. Generate visualization plot

**Outputs**:
- Results: `src/experiments/results/results_*.csv`
- Plot: `figures/truthfulqa_results.png`
