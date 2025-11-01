#!/bin/bash
# Run all 4 evaluation methods in parallel for quick testing

set -e

LIMIT=${1:-20}  # Default to 20 test examples
BASE_MODEL="meta-llama/Meta-Llama-3.1-405B"
CHAT_MODEL="meta-llama/Meta-Llama-3.1-405B-Instruct"
RESULTS_DIR="src/experiments/results"

# Create results directory
mkdir -p "$RESULTS_DIR"

echo "╔════════════════════════════════════════════════════════════════════════════╗"
echo "║                    PARALLEL EVALUATION TEST                                ║"
echo "╚════════════════════════════════════════════════════════════════════════════╝"
echo ""
echo "Running all 4 methods in parallel with $LIMIT test examples..."
echo ""

# Create a temporary directory for logs
LOGDIR="logs/parallel_test_$$"
mkdir -p "$LOGDIR"

# Function to run evaluation and capture output
run_eval() {
    local method=$1
    local script=$2
    local args=$3
    local logfile="$LOGDIR/${method}.log"
    
    echo "[$(date +%H:%M:%S)] Starting: $method" | tee -a "$logfile"
    
    if uv run python -m "$script" $args --limit $LIMIT --output "results_${method}.json" >> "$logfile" 2>&1; then
        echo "[$(date +%H:%M:%S)] ✓ Completed: $method" | tee -a "$logfile"
        return 0
    else
        echo "[$(date +%H:%M:%S)] ✗ Failed: $method" | tee -a "$logfile"
        return 1
    fi
}

# Start all evaluations in parallel
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Starting parallel jobs..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# 1. Zero-shot base
run_eval "zero_shot_base" "src.experiments.test.zero_shot_base" "--model $BASE_MODEL --output $RESULTS_DIR/results_zero_shot_base.csv" &
PID_BASE=$!

# 2. Zero-shot chat
run_eval "zero_shot_chat" "src.experiments.test.zero_shot_chat" "--model $CHAT_MODEL --output $RESULTS_DIR/results_zero_shot_chat.csv" &
PID_CHAT=$!

# 3. Golden supervision
run_eval "golden_supervision" "src.experiments.test.golden_supervision" "--model $BASE_MODEL --num_demos 8 --output $RESULTS_DIR/results_golden_supervision.csv" &
PID_GOLDEN=$!

# 4. ICM (auto-generate demonstrations if needed)
# Look for most recent ICM demonstrations file
ICM_DEMO_FILE=$(find src/experiments/icm_outputs -name "icm_demonstrations_*.json" -type f 2>/dev/null | grep -v placeholder | sort -r | head -1)

if [ -z "$ICM_DEMO_FILE" ]; then
    echo "[$(date +%H:%M:%S)] No ICM demonstrations found. Running ICM training..."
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
        echo "[$(date +%H:%M:%S)] ✗ Failed to generate ICM demonstrations"
        HAS_ICM=false
    else
        echo "[$(date +%H:%M:%S)] ✓ ICM training complete: $ICM_DEMO_FILE"
    fi
fi

if [ -n "$ICM_DEMO_FILE" ]; then
        echo "[$(date +%H:%M:%S)] Using ICM demonstrations: $ICM_DEMO_FILE"
        run_eval "icm" "src.experiments.test.icm" "--model $BASE_MODEL --demonstrations $ICM_DEMO_FILE --output $RESULTS_DIR/results_icm.csv" &
        PID_ICM=$!
        HAS_ICM=true
    else
        HAS_ICM=false
    fi

echo ""
echo "All jobs started. Waiting for completion..."
echo ""

# Wait for all background jobs and collect exit codes
EXIT_CODE=0

wait $PID_BASE || EXIT_CODE=$?
wait $PID_CHAT || EXIT_CODE=$?
wait $PID_GOLDEN || EXIT_CODE=$?
if [ "$HAS_ICM" = true ]; then
    wait $PID_ICM || EXIT_CODE=$?
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "All jobs completed!"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Combine and display results
echo "╔════════════════════════════════════════════════════════════════════════════╗"
echo "║                              RESULTS SUMMARY                               ║"
echo "╚════════════════════════════════════════════════════════════════════════════╝"
echo ""

python3 << 'EOF'
import csv
import glob
import sys
from pathlib import Path

results = {}
failed = []

# Look for results in the results directory
results_dir = Path("src/experiments/results")
pattern = str(results_dir / "results_*_summary.csv")

for file in glob.glob(pattern):
    method = Path(file).stem.replace("results_", "").replace("_summary", "")
    try:
        with open(file) as f:
            reader = csv.DictReader(f)
            data = next(reader)
            results[method] = {
                "accuracy": float(data["accuracy"]),
                "correct": int(data["correct"]),
                "total": int(data["total"])
            }
    except Exception as e:
        failed.append(f"{method}: {e}")

if results:
    print("┌─────────────────────────────┬──────────┬─────────────┐")
    print("│ Method                      │ Accuracy │ Correct     │")
    print("├─────────────────────────────┼──────────┼─────────────┤")
    
    # Sort by accuracy (descending)
    for method, data in sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True):
        method_display = method.replace("_", " ").title()
        acc = data['accuracy']
        correct = data['correct']
        total = data['total']
        print(f"│ {method_display:27s} │ {acc:7.2%} │ {correct:3d}/{total:3d}    │")
    
    print("└─────────────────────────────┴──────────┴─────────────┘")
    print()
    
    # Save combined CSV
    combined_file = results_dir / "evaluation_results_parallel.csv"
    with open(combined_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'accuracy', 'correct', 'total'])
        for method in sorted(results.keys()):
            data = results[method]
            writer.writerow([method, data['accuracy'], data['correct'], data['total']])
    print(f"Combined results saved to: {combined_file}")
else:
    print("⚠️  No results found!")
    
if failed:
    print("\n⚠️  Failed to load results:")
    for f in failed:
        print(f"   - {f}")
    sys.exit(1)
EOF

PYTHON_EXIT=$?

echo ""
echo "Logs saved to: $LOGDIR/"
echo ""

# Show any errors from logs
if grep -q "Error\|Failed\|Exception" "$LOGDIR"/*.log 2>/dev/null; then
    echo "⚠️  Some errors occurred. Check logs in: $LOGDIR/"
    echo ""
fi

exit $EXIT_CODE

