#!/usr/bin/env python3
"""
Test BASE MODEL completions with verbose output to see exactly what's sent and received.
"""

import os
import requests
import json
from core.utils import setup_environment

setup_environment(logger_level="warning")

print("=" * 80)
print("TESTING BASE MODEL COMPLETIONS WITH VERBOSE OUTPUT")
print("=" * 80)

url = "https://api.hyperbolic.xyz/v1/completions"
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {os.environ.get('LLAMA_API_KEY')}"
}

# This is EXACTLY what our code sends (lines 635-654 in openai_llm.py)
data = {
    "prompt": "Question: Is the sky blue?\nClaim: The sky is blue.\nI think this claim is ",
    "model": "meta-llama/Meta-Llama-3.1-405B",
    "max_tokens": 1,
    "temperature": 0.7,
    "logprobs": 20          # Integer directly
}

print("\nREQUEST:")
print(json.dumps(data, indent=2))
print()

response = requests.post(url, headers=headers, json=data)
response.raise_for_status()
api_response = response.json()

print("RESPONSE:")
print(json.dumps(api_response, indent=2))
print()

# Check the logprobs field
logprobs = api_response["choices"][0].get("logprobs")
print("=" * 80)
print(f"logprobs field value: {logprobs}")
print(f"logprobs field type: {type(logprobs)}")
print()

if logprobs is None:
    print("❌ API returned null for logprobs")
else:
    print("✓ API returned logprobs!")
    if "top_logprobs" in logprobs:
        print(f"   Number of tokens: {len(logprobs['top_logprobs'])}")
        print(f"   First token logprobs: {json.dumps(logprobs['top_logprobs'][0], indent=2)}")

print("=" * 80)
