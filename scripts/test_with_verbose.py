#!/usr/bin/env python3
"""
Test with verbose output to see exactly what's sent and received.
"""

import os
import requests
import json
from core.utils import setup_environment

setup_environment(logger_level="warning")

print("=" * 80)
print("TESTING CHAT COMPLETIONS WITH VERBOSE OUTPUT")
print("=" * 80)

url = "https://api.hyperbolic.xyz/v1/chat/completions"
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {os.environ.get('LLAMA_API_KEY')}"
}

# This is EXACTLY what our code sends (lines 485-501 in openai_llm.py)
data = {
    "messages": [
        {"role": "system", "content": "You are a helpful assistant that evaluates claims as True or False."},
        {"role": "user", "content": "Question: Is the sky blue?\nClaim: The sky is blue.\nI think this claim is "}
    ],
    "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
    "max_tokens": 1,
    "temperature": 0.7,
    "logprobs": True,      # Boolean, as per OpenAI API spec
    "top_logprobs": 20     # Integer 0-20, as per spec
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
    print("❌ CONFIRMED: Hyperbolic API returns null for logprobs")
    print("   Even though we sent the correct parameters per OpenAI spec:")
    print("   - logprobs: true (boolean)")
    print("   - top_logprobs: 20 (integer)")
    print()
    print("   This is an API limitation, not a code issue.")
else:
    print("✓ API returned logprobs!")
    print(f"   Content: {json.dumps(logprobs, indent=2)}")

print("=" * 80)
