# Solution: How to Get Logprobs for Llama Instruct Models

## Problem Summary

**Hyperbolic API does NOT return logprobs for chat completions**, even though:
- ✅ We send the correct parameters (`logprobs: true`, `top_logprobs: 20`)
- ✅ The API accepts the request without error
- ❌ The response returns `logprobs: null`

## What We Tested

### Test 1: Chat Completions with Instruct Model ❌
```json
POST https://api.hyperbolic.xyz/v1/chat/completions
{
  "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
  "messages": [...],
  "logprobs": true,
  "top_logprobs": 20
}
→ Response: "logprobs": null
```

### Test 2: Completions with Base Model ✅
```json
POST https://api.hyperbolic.xyz/v1/completions
{
  "model": "meta-llama/Meta-Llama-3.1-405B",
  "prompt": "...",
  "logprobs": 20
}
→ Response: Returns full logprobs!
```

### Test 3: Completions with Instruct Model ❌
```json
POST https://api.hyperbolic.xyz/v1/completions
{
  "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
  "prompt": "...",
  "logprobs": 20
}
→ Response: 500 Server Error
```

## Available Options

### Option 1: Switch to vLLM (RECOMMENDED)

Deploy your own vLLM server which DOES support logprobs for chat completions:

```bash
# Install vLLM
pip install vllm

# Start server with Llama 3.1 405B Instruct
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Meta-Llama-3.1-405B-Instruct \
  --dtype bfloat16 \
  --tensor-parallel-size 8
```

Then update your code to point to your vLLM endpoint:
```python
url = "http://your-vllm-server:8000/v1/chat/completions"
```

**Pros:**
- ✅ Supports logprobs for chat completions
- ✅ Full control over deployment
- ✅ Can enable prefix caching for speed

**Cons:**
- ❌ Requires GPU infrastructure (8x A100/H100 for 405B)
- ❌ Setup and maintenance overhead

### Option 2: Use Alternative API Providers

Switch to an API provider that supports logprobs for chat:

**OpenAI API:**
```python
# Works with GPT-4, supports logprobs
url = "https://api.openai.com/v1/chat/completions"
```

**Together AI:**
```python
# Supports Llama models with logprobs
url = "https://api.together.xyz/v1/chat/completions"
```

**Pros:**
- ✅ Managed service
- ✅ Supports logprobs for chat

**Cons:**
- ❌ May have different pricing
- ❌ Requires new API key
- ❌ Llama 405B may not be available

### Option 3: Modify Code to Use Base Model

Since base model works with completions endpoint:

**Change:**
```python
# FROM:
model = "meta-llama/Meta-Llama-3.1-405B-Instruct"
endpoint = "/v1/chat/completions"

# TO:
model = "meta-llama/Meta-Llama-3.1-405B"  # Base model
endpoint = "/v1/completions"
```

**Pros:**
- ✅ Works with current Hyperbolic API
- ✅ Gets logprobs

**Cons:**
- ❌ Base model is not instruction-tuned
- ❌ May have worse performance
- ❌ Different prompt format required
- ❌ Defeats the purpose of comparing base vs instruct

### Option 4: Use Completions Format for Chat Models (WORKAROUND)

Manually format chat messages as a single prompt string:

**Before (chat completions - doesn't work):**
```python
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Question: ..."}
]
```

**After (completions format - might work):**
```python
prompt = "System: You are a helpful assistant.\n\nUser: Question: ...\n\nAssistant:"
```

Then use `/v1/completions` endpoint.

**Pros:**
- ✅ Might get logprobs
- ✅ Uses Hyperbolic API

**Cons:**
- ❌ Loses chat template formatting
- ❌ May degrade model quality
- ❌ Instruct model gives 500 error (we tested this)

### Option 5: Accept Invalid Chat Results (NOT RECOMMENDED)

Keep current code but add disclaimers.

**Pros:**
- ✅ No code changes needed

**Cons:**
- ❌ Chat model results are completely invalid
- ❌ Misleading evaluation
- ❌ Cannot compare base vs instruct

## Our Recommendation

**Use vLLM** if you need accurate base vs instruct comparison:

1. **Deploy vLLM server** with both models
2. **Update API endpoint** in code to point to vLLM
3. **Run evaluation** - both will return logprobs correctly
4. **Get valid results** for proper comparison

If vLLM deployment is not feasible:
- Use **Together AI** or **OpenAI** for managed solution
- Or **only evaluate base models** with Hyperbolic

## Why This Matters

Without logprobs for chat models:
- All predictions default to 0 (False)
- Accuracy is just label distribution (57% false labels = 57% accuracy)
- Cannot make ANY conclusions about chat vs base performance
- The entire evaluation is invalid

## Current Status

- ✅ **Base model**: Working correctly with logprobs
- ❌ **Chat model**: Broken - returns null logprobs
- 📝 **Documentation**: Claims to support logprobs but doesn't work
- 🐛 **Hyperbolic bug**: API limitation or incomplete implementation

---

**Bottom Line:** To properly evaluate Llama 3.1 405B Instruct with logprobs, you **must switch away from Hyperbolic's chat completions endpoint** to a provider/solution that actually returns logprobs.
