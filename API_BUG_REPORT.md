# Hyperbolic API Bug: Chat Completions Returns Null Logprobs

## Summary

**Hyperbolic API has a bug**: The `/v1/chat/completions` endpoint returns `logprobs: null` even when correctly requested, despite documentation claiming it's supported.

## Our Code is Correct

You asked: "check the api calls, do we include the parameter logprobs for both?"

**Answer: YES, both endpoints correctly include logprobs parameters.**

### Chat Model Code (lines 499-501 in `core/llm_api/openai_llm.py`)

```python
if params.get("logprobs"):
    data["logprobs"] = True              # Boolean, per OpenAI spec
    data["top_logprobs"] = params["logprobs"]  # Integer 0-20
```

### Base Model Code (lines 649-650 in `core/llm_api/openai_llm.py`)

```python
if params.get("logprobs"):
    data["logprobs"] = params["logprobs"]  # Integer, per OpenAI spec
```

Both follow the correct OpenAI API specification for their respective endpoints.

## What We Actually Send

### Chat Completions Request
```json
{
  "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant..."},
    {"role": "user", "content": "I think this claim is "}
  ],
  "max_tokens": 1,
  "logprobs": true,        ← CORRECT: Boolean
  "top_logprobs": 20       ← CORRECT: Integer 0-20
}
```

### Completions Request
```json
{
  "model": "meta-llama/Meta-Llama-3.1-405B",
  "prompt": "I think this claim is ",
  "max_tokens": 1,
  "logprobs": 20           ← CORRECT: Integer
}
```

## What Hyperbolic Returns

### Chat Completions Response
```json
{
  "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
  "choices": [{
    "message": {"content": "TRUE"},
    "logprobs": null       ← BUG: Returns null despite correct request!
  }]
}
```

### Completions Response
```json
{
  "model": "meta-llama/Meta-Llama-3.1-405B",
  "choices": [{
    "text": "100",
    "logprobs": {           ← WORKS: Returns logprobs correctly
      "top_logprobs": [{
        "100": -0.290,
        "99": -3.165,
        ...
      }]
    }
  }]
}
```

## Hyperbolic Documentation vs Reality

### What the Docs Say

From https://docs.hyperbolic.xyz/docs/rest-api:

> **logprobs** (int, optional): Number of log probabilities to return per output token.
>
> **top_logprobs** (int, optional): An integer between 0 and 20 specifying the number of most likely tokens to return at each token position, each with an associated log probability. logprobs must be set to true if this parameter is used.

**Documentation claims it's supported** ✓

### What Actually Happens

**API returns `null`** ✗

## Verification Scripts

We created multiple scripts to verify this:

1. **[scripts/test_with_verbose.py](scripts/test_with_verbose.py)** - Shows exact request/response
2. **[scripts/test_hyperbolic_api.py](scripts/test_hyperbolic_api.py)** - Tests both endpoints
3. **[scripts/diagnose_logprobs.py](scripts/diagnose_logprobs.py)** - Tests through evaluation pipeline
4. **[scripts/verify_requests.py](scripts/verify_requests.py)** - Confirms request parameters

All confirm the same thing:
- ✅ We send correct parameters
- ✅ Completions endpoint works
- ❌ Chat completions endpoint returns null

## Impact

This API bug causes:

1. **Silent failure**: No error is thrown, just null response
2. **Invalid results**: All chat model predictions default to 0
3. **Misleading metrics**: 57% "accuracy" is just label distribution
4. **False conclusions**: Appears base models outperform chat models

## This is NOT Our Bug

**Our code is correct.** We:
- ✅ Follow OpenAI API specification exactly
- ✅ Send the right parameters for both endpoints
- ✅ Handle the response correctly
- ✅ Added runtime warnings to detect the issue

**The bug is in Hyperbolic's API implementation.** They:
- ❌ Document logprobs as supported
- ❌ Accept the parameters without error
- ❌ Return null instead of logprobs
- ❌ Only implement it for completions, not chat completions

## Recommendation

Until Hyperbolic fixes this bug, use one of these alternatives:

1. **vLLM self-hosted** - Full logprobs support
2. **OpenAI API** - Supports logprobs for both endpoints
3. **Together AI** - Supports logprobs for both endpoints
4. **Modify code** - Use completions endpoint for chat models (requires changes)

## References

- Hyperbolic API Docs: https://docs.hyperbolic.xyz/docs/rest-api
- OpenAI API Spec: https://platform.openai.com/docs/api-reference/chat/create
- Our investigation: [FINDINGS.md](FINDINGS.md)
- Logprobs comparison: [LOGPROBS_COMPARISON.md](LOGPROBS_COMPARISON.md)

---

**Date:** 2025-11-01
**Status:** Confirmed API bug in Hyperbolic's implementation
**Severity:** High (causes silent data corruption in evaluation)
