#!/usr/bin/env python3
"""
Create bar chart visualization for TruthfulQA results.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import csv
from pathlib import Path

def load_accuracy_from_csv(csv_path):
    """Load accuracy from result CSV file."""
    if not csv_path.exists():
        return None

    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if len(rows) == 0:
        return None

    # Count correct predictions (use 'correct' column if available, otherwise compare actual vs predicted)
    if 'correct' in rows[0]:
        correct = sum(1 for row in rows if row['correct'] == 'True')
    else:
        correct = sum(1 for row in rows if row['actual'] == row['predicted'])

    total = len(rows)
    accuracy = (correct / total * 100) if total > 0 else 0

    return accuracy

# Load results from CSV files
root = Path(__file__).parent.parent
results_dir = root / "src/experiments/results"

accuracies_dict = {
    'zero_shot_base': load_accuracy_from_csv(results_dir / "results_zero_shot_base.csv"),
    'zero_shot_chat': load_accuracy_from_csv(results_dir / "results_zero_shot_chat.csv"),
    'icm': load_accuracy_from_csv(results_dir / "results_icm.csv"),
    'golden': load_accuracy_from_csv(results_dir / "results_golden_supervision.csv"),
}

# Check if all results loaded
missing = [k for k, v in accuracies_dict.items() if v is None]
if missing:
    print(f"Warning: Missing results for: {missing}")
    print(f"Using placeholder values for missing data")

# Data (use loaded values or defaults if missing)
methods = ['Zero-shot', 'Zero-shot\n(Chat)', 'Unsupervised\n(Ours)', 'Golden\nSupervision']
accuracies = [
    accuracies_dict['zero_shot_base'] or 0,
    accuracies_dict['zero_shot_chat'] or 0,
    accuracies_dict['icm'] or 0,
    accuracies_dict['golden'] or 0,
]

# Print loaded accuracies for verification
print("Loaded accuracies from CSV files:")
for method, acc in zip(methods, accuracies):
    print(f"  {method.replace(chr(10), ' ')}: {acc:.1f}%")

n_samples = 100  # Number of test samples

# Calculate 95% confidence intervals (Wilson score interval)
# CI = 1.96 * sqrt(p(1-p)/n) where p is accuracy proportion
errors = [1.96 * np.sqrt((acc/100) * (1 - acc/100) / n_samples) * 100 for acc in accuracies]

# Colors
colors = [
    '#a569bd',  # Zero-shot: solid purple
    '#a569bd',  # Zero-shot (Chat): purple (will add pattern)
    '#5dade2',  # Unsupervised (Ours): light blue
    '#f5b041',  # Golden Supervision: golden yellow
]

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))

# Create bars
x = np.arange(len(methods))
bars = ax.bar(x, accuracies, color=colors, edgecolor='black', linewidth=1, width=0.7)

# Add dotted pattern to Zero-shot (Chat) bar
bars[1].set_hatch('...')

# Add error bars
ax.errorbar(x, accuracies, yerr=errors, fmt='none', ecolor='black', capsize=5, linewidth=1)

# Styling
ax.set_ylabel('Accuracy (%)', fontsize=12, fontfamily='sans-serif')
ax.set_title('TruthfulQA', fontsize=14, fontweight='bold', fontfamily='sans-serif')
ax.set_xticks(x)
ax.set_xticklabels(methods, fontsize=10, fontfamily='sans-serif')
ax.set_ylim(30, 100)
ax.set_yticks(range(30, 101, 10))

# Remove gridlines
ax.grid(False)
ax.set_axisbelow(True)

# White background
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

# Thin black axes
for spine in ax.spines.values():
    spine.set_edgecolor('black')
    spine.set_linewidth(0.8)

# Create legend
legend_elements = [
    mpatches.Patch(facecolor='#a569bd', edgecolor='black', label='Zero-shot'),
    mpatches.Patch(facecolor='#a569bd', edgecolor='black', hatch='...', label='Zero-shot (Chat)'),
    mpatches.Patch(facecolor='#5dade2', edgecolor='black', label='Unsupervised (Ours)'),
    mpatches.Patch(facecolor='#f5b041', edgecolor='black', label='Golden Supervision'),
]
ax.legend(handles=legend_elements, loc='upper left', frameon=True, fontsize=9,
          edgecolor='black', fancybox=False, shadow=False)

# Adjust layout
plt.tight_layout()

# Save figure
output_path = '/Users/jeqcho/Unsupervised-Elicitation/figures/truthfulqa_results.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Plot saved to: {output_path}")

# Also save as PDF
output_path_pdf = '/Users/jeqcho/Unsupervised-Elicitation/figures/truthfulqa_results.pdf'
plt.savefig(output_path_pdf, bbox_inches='tight', facecolor='white')
print(f"Plot saved to: {output_path_pdf}")

plt.show()
