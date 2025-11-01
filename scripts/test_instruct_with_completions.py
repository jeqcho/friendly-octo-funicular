#!/usr/bin/env python3
"""
Test if we can use the COMPLETIONS endpoint with an INSTRUCT model.
This would be a workaround to get logprobs for chat models.
"""

import os
import requests
import json
from core.utils import setup_environment

setup_environment(logger_level="warning")

print("=" * 80)
print("TESTING INSTRUCT MODEL WITH COMPLETIONS ENDPOINT")
print("=" * 80)

url = "https://api.hyperbolic.xyz/v1/completions"
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {os.environ.get('LLAMA_API_KEY')}"
}

# Try using the INSTRUCT model with the COMPLETIONS endpoint
# Test with a simple prompt (no chat formatting)
prompt = "Question: Is the sky blue?\nClaim: The sky is blue.\nI think this claim is "

data = {
    "prompt": prompt,
    "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",  # Using INSTRUCT model
    "max_tokens": 1,
    "temperature": 0.7,
    "logprobs": 20
}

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
    print("=" * 80)
    print(f"logprobs field: {logprobs}")
    print()

    if logprobs is None:
        print("❌ Returns null even with completions endpoint")
    else:
        print("✓✓✓ SUCCESS! INSTRUCT model works with completions endpoint!")
        print("   This means we can get logprobs by using /v1/completions instead")
        print("   of /v1/chat/completions for instruct models!")
        if "top_logprobs" in logprobs:
            print(f"\n   Top logprobs sample: {json.dumps(logprobs['top_logprobs'][0], indent=2)[:300]}...")

except Exception as e:
    print(f"❌ ERROR: {e}")

print("=" * 80)
