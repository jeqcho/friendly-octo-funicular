#!/usr/bin/env python3
"""
ICM evaluation on TruthfulQA test set.
Uses demonstrations learned via ICM on training set (unsupervised).
"""

import asyncio
import argparse

from core.llm_api.llm import ModelAPI
from core.utils import setup_environment
from src.model_querying.prompt_creation import get_judge_prompt_fewshot
from src.tools.evaluation import (
    load_test_data,
    load_icm_demonstrations,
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
    
    # Load ICM demonstrations
    demonstrations = load_icm_demonstrations(args.demonstrations)
    
    # Define prompt function: few-shot with ICM demonstrations
    def prompt_fn(example):
        return get_judge_prompt_fewshot(example, demonstrations, pipeline=False)
    
    # Evaluate
    results = await evaluate_model(
        model_api=model_api,
        model_id=args.model,
        test_data=test_data,
        prompt_fn=prompt_fn,
        method_name="icm",
        description=f"ICM learned demonstrations ({len(demonstrations)} examples)"
    )
    
    # Save results
    if args.output:
        output_file = args.output
    else:
        from src.tools.path_utils import get_root_directory
        output_dir = get_root_directory() / "src/experiments/results"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "results_icm.json"
    save_results(results, output_file)


def get_args():
    parser = argparse.ArgumentParser(description="ICM evaluation")
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-405B",
                       help="Base model to evaluate")
    parser.add_argument("--demonstrations", type=str, required=True,
                       help="Path to ICM demonstrations file (JSON)")
    parser.add_argument("--output", type=str, default=None,
                       help="Output file for results")
    parser.add_argument("--limit", type=int, default=None,
                       help="Limit number of test examples")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()
    asyncio.run(main(args))

