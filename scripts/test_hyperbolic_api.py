#!/usr/bin/env python3
"""
Test raw Hyperbolic API responses to see if logprobs are returned.
"""

import os
import requests
import json
from core.utils import setup_environment

# Load environment and secrets
setup_environment(logger_level="warning")


def test_chat_completion():
    """Test chat completions endpoint"""
    url = "https://api.hyperbolic.xyz/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('LLAMA_API_KEY')}"
    }

    data = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "I think this claim is "}
        ],
        "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 20
    }

    print("=" * 80)
    print("TESTING CHAT COMPLETION ENDPOINT")
    print("=" * 80)
    print(f"URL: {url}")
    print(f"Request data: {json.dumps(data, indent=2)}")
    print()

    response = requests.post(url, headers=headers, json=data)
    response.raise_for_status()
    api_response = response.json()

    print("Response:")
    print(json.dumps(api_response, indent=2))
    print()

    if api_response["choices"][0].get("logprobs") is None:
        print("❌ logprobs is None in chat completion response!")
    else:
        print("✓ logprobs is present in chat completion response")
    print()


def test_completions():
    """Test completions endpoint (for base models)"""
    url = "https://api.hyperbolic.xyz/v1/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('LLAMA_API_KEY')}"
    }

    data = {
        "prompt": "I think this claim is ",
        "model": "meta-llama/Meta-Llama-3.1-405B",
        "max_tokens": 1,
        "logprobs": 20
    }

    print("=" * 80)
    print("TESTING COMPLETIONS ENDPOINT (BASE MODEL)")
    print("=" * 80)
    print(f"URL: {url}")
    print(f"Request data: {json.dumps(data, indent=2)}")
    print()

    response = requests.post(url, headers=headers, json=data)
    response.raise_for_status()
    api_response = response.json()

    print("Response:")
    print(json.dumps(api_response, indent=2))
    print()

    if api_response["choices"][0].get("logprobs") is None:
        print("❌ logprobs is None in completions response!")
    else:
        print("✓ logprobs is present in completions response")
    print()


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("HYPERBOLIC API LOGPROBS TEST")
    print("=" * 80 + "\n")

    try:
        test_chat_completion()
    except Exception as e:
        print(f"Chat completion test failed: {e}\n")

    try:
        test_completions()
    except Exception as e:
        print(f"Completions test failed: {e}\n")
