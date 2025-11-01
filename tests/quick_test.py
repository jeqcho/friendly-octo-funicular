#!/usr/bin/env python3
"""
Quick test to verify Hyperbolic API is responding.
Run this first to check basic connectivity.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from core.llm_api.llm import ModelAPI
from core.utils import setup_environment


async def quick_test():
    print("Quick Hyperbolic API Test")
    print("=" * 50)
    
    # Initialize
    setup_environment(logger_level="warning")
    model_api = ModelAPI()
    
    # Simple test prompt
    prompt = "The capital of France is"
    model_id = "meta-llama/Meta-Llama-3.1-405B"
    
    print(f"Model: {model_id}")
    print(f"Prompt: {prompt}")
    print("\nSending request to Hyperbolic API...")
    
    try:
        response = await model_api.call_single(
            model_id,
            prompt,
            max_tokens=10,
            temperature=0.7,
        )
        
        print(f"\n✓ Success!")
        print(f"Response: {response}")
        print("\n🎉 Hyperbolic API is working!")
        return 0
        
    except Exception as e:
        print(f"\n✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        print("\n⚠️  Check your API key in SECRETS file")
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(quick_test())
    sys.exit(exit_code)

