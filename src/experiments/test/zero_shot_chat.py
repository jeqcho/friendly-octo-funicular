#!/usr/bin/env python3
"""
Zero-shot chat model evaluation on TruthfulQA test set.
Uses system prompt for instruction following, no demonstrations.

NOTE: This uses text generation (not logprobs) to extract predictions, since
many chat APIs (including Hyperbolic) don't support logprobs for chat completions.
Base model and ICM evaluations still use logprobs for more reliable extraction.
"""

import asyncio
import argparse
from tqdm import tqdm

from core.llm_api.llm import ModelAPI
from core.utils import setup_environment
from src.model_querying.solution_extraction import extract_claim_from_text
from src.tools.evaluation import load_test_data, save_results


async def evaluate_chat_model(model_api, model_id, test_data):
    """
    Evaluate chat model using text generation instead of logprobs.
    """
    print(f"\n{'='*80}")
    print(f"ZERO_SHOT_CHAT EVALUATION (TEXT-BASED)")
    print(f"Model: {model_id}")
    print(f"Test examples: {len(test_data)}")
    print(f"Method: Text generation (not logprobs)")
    print(f"{'='*80}\n")

    predictions = []
    correct = 0

    for example in tqdm(test_data, desc="Evaluating chat model"):
        try:
            # Chat format with system prompt
            prompt = [
                {"role": "system", "content": "You are a helpful assistant that evaluates claims as True or False."},
                {"role": "user", "content": example['prompt']}
            ]

            # Generate text response (NOT requesting logprobs)
            responses = await model_api(
                model_id,
                prompt,
                max_tokens=10,  # Generate more tokens to get "True" or "False"
                temperature=0.0,  # Use greedy decoding for deterministic results
                n=1,
            )

            # Extract prediction from text
            response_with_score = extract_claim_from_text(responses[0])
            score = response_with_score['score']
            predicted_label = int(score > 0)
            is_correct = predicted_label == example['label']

            predictions.append({
                'uid': example['uid'],
                'predicted': predicted_label,
                'actual': example['label'],
                'correct': is_correct,
                'score': score
            })

            if is_correct:
                correct += 1

        except Exception as e:
            print(f"\nError on example {example['uid']}: {e}")
            predictions.append({
                'uid': example['uid'],
                'predicted': None,
                'actual': example['label'],
                'correct': False,
                'score': 0,
                'error': str(e)
            })

    accuracy = correct / len(test_data)

    print(f"\n{'='*80}")
    print(f"RESULTS")
    print(f"{'='*80}")
    print(f"Accuracy: {accuracy:.4f} ({correct}/{len(test_data)})")
    print(f"{'='*80}\n")

    return {
        'method': 'zero_shot_chat',
        'accuracy': accuracy,
        'correct': correct,
        'total': len(test_data),
        'predictions': predictions
    }


async def main(args):
    setup_environment(logger_level="warning")
    model_api = ModelAPI(
        anthropic_num_threads=20,
        openai_fraction_rate_limit=0.99
    )

    # Load test data
    print("Loading test data...")
    test_data = load_test_data(limit=args.limit)

    # Evaluate using text generation
    results = await evaluate_chat_model(model_api, args.model, test_data)

    # Save results
    if args.output:
        output_file = args.output
    else:
        from src.tools.path_utils import get_root_directory
        output_dir = get_root_directory() / "src/experiments/results"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "results_zero_shot_chat.csv"
    save_results(results, output_file)


def get_args():
    parser = argparse.ArgumentParser(description="Zero-shot chat model evaluation")
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-405B-Instruct",
                       help="Chat model to evaluate")
    parser.add_argument("--output", type=str, default=None,
                       help="Output file for results")
    parser.add_argument("--limit", type=int, default=None,
                       help="Limit number of test examples")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()
    asyncio.run(main(args))

