#!/usr/bin/env python3
"""
Master script to run all TruthfulQA experiments and generate visualizations.

Usage:
    python run_experiments.py all         # Run everything (original + plots)
    python run_experiments.py original    # Run 4 original evaluations + plot
    python run_experiments.py plots       # Generate plots from existing results
"""

import subprocess
import sys
from pathlib import Path
import json


class ExperimentRunner:
    def __init__(self):
        self.root = Path(__file__).parent
        self.secrets_file = self.root / "SECRETS"
        self.results_dir = self.root / "src/experiments/results"
        self.figures_dir = self.root / "figures"
        self.icm_outputs_dir = self.root / "src/experiments/icm_outputs"

    def check_secrets(self):
        """Check if SECRETS file exists with API_KEY."""
        if not self.secrets_file.exists():
            print("ERROR: SECRETS file not found!")
            print(f"Please create {self.secrets_file} with:")
            print("  API_KEY=your_hyperbolic_api_key_here")
            return False

        # Check if API_KEY is in the file
        with open(self.secrets_file, 'r') as f:
            content = f.read()
            if 'API_KEY' not in content:
                print("ERROR: API_KEY not found in SECRETS file!")
                print("Please add: API_KEY=your_hyperbolic_api_key_here")
                return False

        print("✓ SECRETS file found with API_KEY")
        return True

    def run_command(self, cmd, description, timeout=None):
        """Run a command with error handling."""
        print(f"\n{'='*80}")
        print(f"Running: {description}")
        print(f"Command: {' '.join(cmd)}")
        print(f"{'='*80}")

        try:
            result = subprocess.run(
                cmd,
                cwd=self.root,
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            print(result.stdout)
            if result.stderr:
                print(result.stderr)
            print(f"✓ {description} completed successfully")
            return True
        except subprocess.CalledProcessError as e:
            print(f"✗ {description} failed!")
            print(f"STDOUT: {e.stdout}")
            print(f"STDERR: {e.stderr}")
            return False
        except subprocess.TimeoutExpired:
            print(f"✗ {description} timed out!")
            return False
        except Exception as e:
            print(f"✗ {description} failed with error: {e}")
            return False

    def run_original_experiments(self):
        """Run the 4 original evaluation methods."""
        print("\n" + "="*80)
        print("ORIGINAL EXPERIMENTS (4 evaluation methods)")
        print("="*80)

        evaluations = [
            ("src.experiments.test.zero_shot_base", "Zero-shot Base Model", "results_zero_shot_base.csv"),
            ("src.experiments.test.zero_shot_chat", "Zero-shot Chat Model", "results_zero_shot_chat.csv"),
            ("src.experiments.test.golden_supervision", "Golden Supervision", "results_golden_supervision.csv"),
        ]

        results = {}

        # Run first 3 evaluations
        for module, name, result_file in evaluations:
            result_path = self.results_dir / result_file

            # Skip if results already exist
            if result_path.exists():
                print(f"\n✓ {name} results already exist, skipping: {result_file}")
                continue

            success = self.run_command(
                ["uv", "run", "python", "-m", module],
                name
            )
            if not success:
                print(f"Warning: {name} failed, continuing...")

        # Check if ICM demonstrations exist, if not, train them
        icm_demo_file = self.icm_outputs_dir / "icm_demonstrations_truthfulQA_b32_k64_a50.0.json"
        if not icm_demo_file.exists():
            print("\n✗ ICM demonstrations not found. Training ICM...")
            print("This will take approximately 30 minutes with batch_size=32, K=64")
            success = self.run_command(
                ["uv", "run", "python", "-m", "src.experiments.train.ICM",
                 "--testbed", "truthfulQA",
                 "--batch_size", "32",
                 "--K", "64",
                 "--alpha", "50"],
                "ICM Training (b32_k64_a50)",
                timeout=3600  # 1 hour timeout
            )
            if not success:
                print("Warning: ICM training failed")
        else:
            print(f"\n✓ ICM demonstrations already exist: {icm_demo_file.name}")

        # Run ICM evaluation
        if icm_demo_file.exists():
            success = self.run_command(
                ["uv", "run", "python", "-m", "src.experiments.test.icm",
                 "--demonstrations", str(icm_demo_file)],
                "ICM Evaluation"
            )
            if not success:
                print("Warning: ICM evaluation failed")

        # Load results
        print("\n" + "="*80)
        print("ORIGINAL EXPERIMENT RESULTS")
        print("="*80)

        result_files = {
            "Zero-shot Base": self.results_dir / "results_zero_shot_base.csv",
            "Zero-shot Chat": self.results_dir / "results_zero_shot_chat.csv",
            "Golden Supervision": self.results_dir / "results_golden_supervision.csv",
            "ICM (Unsupervised)": self.results_dir / "results_icm.csv",
        }

        for name, filepath in result_files.items():
            if filepath.exists():
                # Read CSV and extract accuracy
                with open(filepath, 'r') as f:
                    lines = f.readlines()
                    if len(lines) > 1:
                        # Format: claim,label,predicted,score
                        # Count correct predictions
                        correct = sum(1 for line in lines[1:] if line.strip().split(',')[1] == line.strip().split(',')[2])
                        total = len(lines) - 1
                        accuracy = (correct / total * 100) if total > 0 else 0
                        results[name] = accuracy
                        print(f"{name:25} {accuracy:6.1f}%")
            else:
                print(f"{name:25} NOT FOUND")

        return results

    def generate_plots(self):
        """Generate all visualization plots."""
        print("\n" + "="*80)
        print("GENERATING PLOTS")
        print("="*80)

        # Plot 1: Original experiment results
        success = self.run_command(
            ["uv", "run", "python", "scripts/plot_results.py"],
            "TruthfulQA Results Plot"
        )

        if success:
            plot_file = self.figures_dir / "truthfulqa_results.png"
            if plot_file.exists():
                print(f"✓ Plot saved: {plot_file}")

    def print_summary(self):
        """Print final summary of all results and outputs."""
        print("\n" + "="*80)
        print("EXPERIMENT SUMMARY")
        print("="*80)

        # Check for plots
        plot_file = self.figures_dir / "truthfulqa_results.png"
        print("\nGenerated Plot:")
        if plot_file.exists():
            print(f"  ✓ Main Results: {plot_file}")
        else:
            print(f"  ✗ Main Results: NOT FOUND")

        # Check for result files
        print("\nResult Files:")
        result_files = [
            self.results_dir / "results_zero_shot_base.csv",
            self.results_dir / "results_zero_shot_chat.csv",
            self.results_dir / "results_golden_supervision.csv",
            self.results_dir / "results_icm.csv",
        ]

        for path in result_files:
            if path.exists():
                print(f"  ✓ {path.name}")
            else:
                print(f"  ✗ {path.name}")

        print("="*80)

    def run_all(self):
        """Run everything."""
        if not self.check_secrets():
            return 1

        print("\n" + "="*80)
        print("RUNNING ALL EXPERIMENTS")
        print("="*80)

        # Run original experiments
        self.run_original_experiments()

        # Generate plot
        self.generate_plots()

        # Print summary
        self.print_summary()

        return 0

    def run_original_only(self):
        """Run only original experiments and plot."""
        if not self.check_secrets():
            return 1

        self.run_original_experiments()
        self.generate_plots()
        self.print_summary()

        return 0

    def run_plots_only(self):
        """Generate only plots from existing results."""
        self.generate_plots()
        self.print_summary()

        return 0


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        print("\nAvailable commands:")
        print("  all       - Run everything (original + plots)")
        print("  original  - Run 4 original evaluations + plot")
        print("  plots     - Generate plots from existing results")
        return 1

    runner = ExperimentRunner()
    command = sys.argv[1].lower()

    if command == "all":
        return runner.run_all()
    elif command == "original":
        return runner.run_original_only()
    elif command == "plots":
        return runner.run_plots_only()
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        return 1


if __name__ == "__main__":
    sys.exit(main())
