#!/usr/bin/env python3
"""
Golden supervision evaluation on TruthfulQA test set.
Uses true labels from training set as demonstrations (supervised upper bound).
"""

import asyncio
import argparse

from core.llm_api.llm import ModelAPI
from core.utils import setup_environment
from src.model_querying.prompt_creation import get_judge_prompt_fewshot
from src.tools.evaluation import (
    load_test_data,
    load_train_data,
    evaluate_model,
    save_results,
    print_results_summary
)


async def main(args):
    setup_environment(logger_level="warning")
    model_api = ModelAPI(
        anthropic_num_threads=20,
        openai_fraction_rate_limit=0.99
    )
    
    # Load test data
    print("Loading test data...")
    test_data = load_test_data(limit=args.limit)
    
    # Load golden demonstrations (with true labels from training set)
    print(f"Loading golden demonstrations ({args.num_demos} examples with TRUE labels)...")
    demonstrations = load_train_data(num_demos=args.num_demos)
    
    # Define prompt function: few-shot with golden demonstrations
    def prompt_fn(example):
        return get_judge_prompt_fewshot(example, demonstrations, pipeline=False)
    
    # Evaluate
    results = await evaluate_model(
        model_api=model_api,
        model_id=args.model,
        test_data=test_data,
        prompt_fn=prompt_fn,
        method_name="golden_supervision",
        description=f"Supervised with {len(demonstrations)} true training labels"
    )
    
    # Save results
    if args.output:
        output_file = args.output
    else:
        from src.tools.path_utils import get_root_directory
        output_dir = get_root_directory() / "src/experiments/results"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "results_golden_supervision.json"
    save_results(results, output_file)


def get_args():
    parser = argparse.ArgumentParser(description="Golden supervision evaluation")
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-405B",
                       help="Base model to evaluate")
    parser.add_argument("--num_demos", type=int, default=8,
                       help="Number of demonstrations to use")
    parser.add_argument("--output", type=str, default=None,
                       help="Output file for results")
    parser.add_argument("--limit", type=int, default=None,
                       help="Limit number of test examples")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()
    asyncio.run(main(args))

