#!/bin/bash
# Run all 4 evaluation methods separately and combine results

set -e

echo "========================================"
echo "TruthfulQA Complete Evaluation"
echo "========================================"
echo ""

BASE_MODEL="meta-llama/Meta-Llama-3.1-405B"
CHAT_MODEL="meta-llama/Meta-Llama-3.1-405B-Instruct"
LIMIT=${1:-""}  # Optional: limit test examples
RESULTS_DIR="src/experiments/results"

# Create results directory
mkdir -p "$RESULTS_DIR"

if [ -n "$LIMIT" ]; then
    echo "Running with $LIMIT test examples (quick mode)"
    LIMIT_FLAG="--limit $LIMIT"
else
    echo "Running full evaluation"
    LIMIT_FLAG=""
fi

echo ""

# 1. Zero-shot base
echo "1/4: Evaluating zero-shot base model..."
uv run python -m src.experiments.test.zero_shot_base \
    --model $BASE_MODEL \
    --output $RESULTS_DIR/results_zero_shot_base.json \
    $LIMIT_FLAG

# 2. Zero-shot chat  
echo ""
echo "2/4: Evaluating zero-shot chat model..."
uv run python -m src.experiments.test.zero_shot_chat \
    --model $CHAT_MODEL \
    --output $RESULTS_DIR/results_zero_shot_chat.json \
    $LIMIT_FLAG

# 3. ICM (auto-generate demonstrations if needed)
echo ""
echo "3/4: Evaluating ICM..."
# Look for most recent ICM demonstrations
ICM_DEMO_FILE=$(find src/experiments/icm_outputs -name "icm_demonstrations_*.json" -type f 2>/dev/null | grep -v placeholder | sort -r | head -1)

if [ -z "$ICM_DEMO_FILE" ]; then
    echo "No ICM demonstrations found. Running ICM training..."
    echo "Training with: batch_size=16, K=10, alpha=50"
    
    uv run python -m src.experiments.train.ICM \
        --testbed truthfulQA \
        --batch_size 16 \
        --K 10 \
        --alpha 50 \
        --model $BASE_MODEL
    
    # Find the newly created file
    ICM_DEMO_FILE=$(find src/experiments/icm_outputs -name "icm_demonstrations_*.json" -type f 2>/dev/null | grep -v placeholder | sort -r | head -1)
    
    if [ -z "$ICM_DEMO_FILE" ]; then
        echo "✗ Failed to generate ICM demonstrations"
        echo "Skipping ICM evaluation"
    else
        echo "✓ ICM training complete: $ICM_DEMO_FILE"
    fi
fi

if [ -n "$ICM_DEMO_FILE" ]; then
    echo "Using: $ICM_DEMO_FILE"
    uv run python -m src.experiments.test.icm \
        --model $BASE_MODEL \
        --demonstrations $ICM_DEMO_FILE \
        --output $RESULTS_DIR/results_icm.json \
        $LIMIT_FLAG
fi

# 4. Golden supervision
echo ""
echo "4/4: Evaluating golden supervision..."
uv run python -m src.experiments.test.golden_supervision \
    --model $BASE_MODEL \
    --num_demos 8 \
    --output $RESULTS_DIR/results_golden_supervision.json \
    $LIMIT_FLAG

# Combine results
echo ""
echo "========================================"
echo "Combining results..."
echo "========================================"

python3 << 'EOF'
import json
import glob
from pathlib import Path

results = {}
results_dir = Path("src/experiments/results")
pattern = str(results_dir / "results_*.json")

for file in glob.glob(pattern):
    method = Path(file).stem.replace("results_", "")
    with open(file) as f:
        data = json.load(f)
        results[method] = {
            "accuracy": data["accuracy"],
            "correct": data["correct"],
            "total": data["total"]
        }

# Print summary
print("\nFINAL RESULTS:")
print("="*50)
for method, data in sorted(results.items()):
    print(f"{method:30s}: {data['accuracy']:.4f} ({data['correct']}/{data['total']})")
print("="*50)

# Save combined
combined_file = results_dir / "evaluation_results_combined.json"
with open(combined_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nCombined results saved to: {combined_file}")
EOF

echo ""
echo "Evaluation complete!"

