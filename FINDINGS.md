# Investigation Findings: Base vs Chat Model Performance

## Executive Summary

**CRITICAL BUG IDENTIFIED**: The finding that "base models perform better than chat models" (68% vs 57%) is **COMPLETELY INVALID**. The chat model evaluation is fundamentally broken due to a Hyperbolic API limitation.

## The Problem

### Observed Results
From [evaluation_results_combined.csv](src/experiments/results/evaluation_results_combined.csv):
- **Golden supervision**: 84% accuracy (84/100)
- **Zero-shot base**: 68% accuracy (68/100)
- **Zero-shot chat**: 57% accuracy (57/100)

### What's Actually Happening

**Chat Model Results are Meaningless:**
- ALL 100 chat model predictions have `predicted=0` and `score=0`
- The 57% "accuracy" is purely coincidental - it's just because 57% of the test examples happen to have `actual=0` (label False)
- The chat model isn't actually making predictions - it's defaulting to 0 because logprobs extraction is failing

**Base Model Results are Valid:**
- Predictions vary between 0 and 1
- Scores range from -7.12 to 8.05
- Predictions are based on actual model logprobs

## Root Cause

### API Limitation Discovered

Through systematic debugging, I discovered that **Hyperbolic API does NOT support logprobs for chat completions**, even though:
1. The code correctly requests logprobs in the API call
2. The request parameters include `"logprobs": True` and `"top_logprobs": 20`
3. The API accepts these parameters without error

### Evidence

**Our Code DOES Request Logprobs for Both:**

**Chat Model Request (OpenAIChatModel - lines 499-501):**
```json
{
  "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
  "messages": [...],
  "logprobs": true,       // ✓ We request it
  "top_logprobs": 20      // ✓ We specify top-k
}
```

**Base Model Request (OpenAIBaseModel - lines 649-650):**
```json
{
  "model": "meta-llama/Meta-Llama-3.1-405B",
  "prompt": "...",
  "logprobs": 20          // ✓ We request it
}
```

**But Hyperbolic API Returns:**

**Chat Completions Response:**
```json
{
  "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
  "choices": [{
    "message": {"content": "It"},
    "logprobs": null  // ❌ Returns null despite our request!
  }]
}
```

**Completions Response:**
```json
{
  "model": "meta-llama/Meta-Llama-3.1-405B",
  "choices": [{
    "text": "99",
    "logprobs": {
      "top_logprobs": [{
        "99": -3.165,
        "100": -0.290,
        ...
      }]
    }  // ✓ Returns logprobs as requested
  }]
}
```

### Code Paths

**Base Model** (working):
- Prompt: Plain string → `/v1/completions` endpoint
- Returns: `logprobs` with top 20 tokens and their probabilities
- Extraction: `get_yes_no_diff_logprobs()` computes `log(P(True)) - log(P(False))`
- Prediction: `1 if score > 0 else 0`

**Chat Model** (broken):
- Prompt: Message list → `/v1/chat/completions` endpoint
- Returns: `logprobs: null`
- Extraction: Falls back to `score=0` when logprobs are None
- Prediction: Always `0` (because `0 > 0` is False)

## Impact on Results

### What the Results Actually Mean

**Current (Invalid) Interpretation:**
- "Base models (68%) outperform chat models (57%) on TruthfulQA"
- "Instruction tuning hurts truthfulness"

**Actual Reality:**
- Base model: 68% accuracy (valid measurement)
- Chat model: **Cannot be evaluated** - no logprobs available
- The 57% is a random artifact of label distribution

### Label Distribution in Test Set

From analyzing the results:
- 57 examples have `label=0` (False claims)
- 43 examples have `label=1` (True claims)

Since chat model always predicts 0:
- Correct on all 57 False examples → 57% accuracy
- Wrong on all 43 True examples → 0% on positives

This is **not a measurement of model performance** - it's just measuring how many False claims are in the dataset.

## Diagnostic Scripts Created

### 1. [diagnose_logprobs.py](scripts/diagnose_logprobs.py)
Tests base vs chat model responses through the full evaluation pipeline.

**Key Output:**
```
BASE MODEL RESPONSE:
  logprobs: [{'100': -0.507, '50': -2.757, ...}]
  Extracted score: 0.374
  Predicted label: 1

CHAT MODEL RESPONSE:
  logprobs: None
  Extracted score: 0
  Predicted label: 0

❌ ISSUE IDENTIFIED: Chat model logprobs are None!
```

### 2. [test_hyperbolic_api.py](scripts/test_hyperbolic_api.py)
Tests raw Hyperbolic API endpoints directly.

**Confirmed:**
- `/v1/completions` (base models): Returns logprobs ✓
- `/v1/chat/completions` (chat models): Returns `null` for logprobs ✗

## Recommended Next Steps

### Option 1: Use Completions Endpoint for Chat Models
Convert chat model prompts to use the completions endpoint instead:
- Format system + user messages as a single string prompt
- Use `/v1/completions` endpoint even for Instruct models
- This requires the base model to support chat-style prompts

### Option 2: Use Different API Provider
Switch to an API that supports logprobs for chat completions:
- OpenAI API supports logprobs for chat completions
- Together AI supports logprobs for chat completions
- Requires API key and potentially cost changes

### Option 3: Alternative Prediction Method
For chat models without logprobs:
- Generate full text completions (not just 1 token)
- Parse "True" or "False" from the text
- Use multiple samples and majority voting
- Note: This changes the evaluation methodology

## Files Modified/Created

1. `scripts/diagnose_logprobs.py` - Diagnostic script for testing evaluation pipeline
2. `scripts/test_hyperbolic_api.py` - Direct API testing script
3. `FINDINGS.md` - This document

## Conclusion

**The claim that "base performs better than chat" is FALSE.**

The evaluation is fundamentally broken for chat models due to a Hyperbolic API limitation. The chat model results cannot be used to draw any conclusions about model performance.

To properly compare base vs instruction-tuned models, one of the following is required:
1. Fix chat model evaluation to get logprobs (switch API or endpoint)
2. Use a different evaluation method that doesn't require logprobs
3. Only compare models that can be evaluated with the same methodology

---

**Investigation Date:** 2025-11-01
**Investigator:** Claude Code
**Issue Status:** Identified - Awaiting fix decision
