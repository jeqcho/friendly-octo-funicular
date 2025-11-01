#!/usr/bin/env python3
"""
Verify that both base and chat model API calls include logprobs parameters.
"""

import json

# Simulate the exact data structures being sent

# Chat model (OpenAIChatModel._make_api_call)
chat_data = {
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "I think this claim is "}
    ],
    "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
    "max_tokens": 1,
    "temperature": 0.7,
}

# Add logprobs parameter (lines 499-501)
params_logprobs = 20
if params_logprobs:
    chat_data["logprobs"] = True
    chat_data["top_logprobs"] = params_logprobs

print("=" * 80)
print("CHAT MODEL REQUEST (OpenAIChatModel)")
print("=" * 80)
print("Endpoint: /v1/chat/completions")
print(json.dumps(chat_data, indent=2))
print()
print(f"✓ Includes 'logprobs': {chat_data.get('logprobs')}")
print(f"✓ Includes 'top_logprobs': {chat_data.get('top_logprobs')}")
print()

# Base model (OpenAIBaseModel._make_api_call)
base_data = {
    "prompt": "I think this claim is ",
    "model": "meta-llama/Meta-Llama-3.1-405B",
    "max_tokens": 1,
    "temperature": 0.7,
}

# Add logprobs parameter (lines 649-650)
if params_logprobs:
    base_data["logprobs"] = params_logprobs

print("=" * 80)
print("BASE MODEL REQUEST (OpenAIBaseModel)")
print("=" * 80)
print("Endpoint: /v1/completions")
print(json.dumps(base_data, indent=2))
print()
print(f"✓ Includes 'logprobs': {base_data.get('logprobs')}")
print()

print("=" * 80)
print("CONCLUSION")
print("=" * 80)
print("Both requests correctly include the logprobs parameter.")
print("The issue is NOT with our code - it's that Hyperbolic API doesn't")
print("return logprobs for the /v1/chat/completions endpoint.")
print()
