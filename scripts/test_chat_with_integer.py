#!/usr/bin/env python3
"""
Test chat completions with INTEGER logprobs instead of boolean.
"""

import os
import requests
import json
from core.utils import setup_environment

setup_environment(logger_level="warning")

print("=" * 80)
print("TESTING CHAT COMPLETIONS WITH INTEGER LOGPROBS")
print("=" * 80)

url = "https://api.hyperbolic.xyz/v1/chat/completions"
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {os.environ.get('LLAMA_API_KEY')}"
}

# Try DIFFERENT variations
tests = [
    {
        "name": "Test 1: INTEGER only (like base model)",
        "data": {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "I think this claim is "}
            ],
            "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
            "max_tokens": 1,
            "logprobs": 20
        }
    },
    {
        "name": "Test 2: Boolean true + top_logprobs (current code)",
        "data": {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "I think this claim is "}
            ],
            "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 20
        }
    }
]

for test in tests:
    print(f"\n{'=' * 80}")
    print(test["name"])
    print('=' * 80)
    data = test["data"]
    print("\nREQUEST:")
    print(json.dumps(data, indent=2))
    print()

    try:
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        api_response = response.json()

        print("RESPONSE:")
        print(json.dumps(api_response, indent=2))
        print()

        # Check the logprobs field
        logprobs = api_response["choices"][0].get("logprobs")
        print(f"logprobs field value: {logprobs}")
        print(f"logprobs field type: {type(logprobs)}")
        print()

        if logprobs is None:
            print(f"❌ {test['name']}: Returns null")
        else:
            print(f"✓✓✓ {test['name']}: SUCCESS! Returns logprobs!")
            print(f"   Logprobs: {json.dumps(logprobs, indent=2)[:500]}...")

    except Exception as e:
        print(f"❌ {test['name']}: ERROR - {e}")

print("\n" + "=" * 80)
