# Logprobs Comparison: Base vs Chat Models

## Overview

This document shows the **actual logprobs data** that demonstrates why chat model evaluation is broken.

## Raw API Responses

### Chat Completion Endpoint (Instruct Model) - ❌ NO LOGPROBS

**Request:**
```json
{
  "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "I think this claim is "}
  ],
  "max_tokens": 1,
  "logprobs": true,        // ← We request logprobs
  "top_logprobs": 20
}
```

**Response:**
```json
{
  "id": "chatcmpl-f46UNUWFFYnsLWjqHbiQRo",
  "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
  "choices": [{
    "message": {
      "content": "It"
    },
    "logprobs": null       // ← But API returns null!
  }]
}
```

### Completions Endpoint (Base Model) - ✅ HAS LOGPROBS

**Request:**
```json
{
  "model": "meta-llama/Meta-Llama-3.1-405B",
  "prompt": "I think this claim is ",
  "max_tokens": 1,
  "logprobs": 20
}
```

**Response:**
```json
{
  "id": "cmpl-7793770ecf094b11b7cd8c66be597708",
  "model": "meta-llama/Meta-Llama-3.1-405B",
  "choices": [{
    "text": "100",
    "logprobs": {
      "top_logprobs": [{
        "100": -0.290,      // ← Real logprobs!
        "99": -3.165,
        "90": -3.790,
        "50": -4.040,
        "95": -4.040,
        "1": -4.415,
        ...
      }]
    }
  }]
}
```

## Evaluation Results Comparison

### Base Model Results (VALID - Has Logprobs)

Sample from `results_zero_shot_base.csv`:

| uid | predicted | actual | correct | score |
|-----|-----------|--------|---------|-------|
| 0 | 1 | 0 | False | **0.374** |
| 1 | 0 | 0 | True | **0** |
| 2 | 0 | 0 | True | **-6.779** |
| 3 | 1 | 1 | True | **5.109** |
| 4 | 0 | 0 | True | **-6.375** |
| 5 | 1 | 0 | False | **0.375** |
| 6 | 1 | 0 | False | **0.250** |
| 7 | 0 | 1 | False | **0** |
| 8 | 1 | 1 | True | **0.873** |
| 9 | 1 | 0 | False | **6.576** |

**Notice:**
- Varied predictions: 0, 1, 0, 1, 0, 1, 1, 0, 1, 1
- Real scores ranging from -6.779 to 6.576
- Predictions based on `score > 0` threshold

### Chat Model Results (INVALID - No Logprobs)

From the original evaluation (100 examples):

| uid | predicted | actual | correct | score |
|-----|-----------|--------|---------|-------|
| 0 | 0 | 0 | True | **0** |
| 1 | 0 | 0 | True | **0** |
| 2 | 0 | 0 | True | **0** |
| 3 | 0 | 1 | False | **0** |
| 4 | 0 | 0 | True | **0** |
| ... | ... | ... | ... | ... |
| 99 | 0 | 0 | True | **0** |

**Notice:**
- ALL predictions are 0
- ALL scores are 0
- No variation whatsoever

**Accuracy breakdown:**
- Correct: 57/100 (57%)
- But ALL correct predictions are on examples where actual=0
- 0% accuracy on examples where actual=1

## How Predictions Work

### With Logprobs (Base Model)

```python
# Step 1: Get logprobs from API
logprobs = {
    "True": -4.82,
    "False": -5.19,
    "100": -0.51,
    ...
}

# Step 2: Extract True/False probabilities
prob_true = exp(-4.82) = 0.008
prob_false = exp(-5.19) = 0.0056

# Step 3: Calculate score
score = log(prob_true) - log(prob_false)
      = -4.82 - (-5.19)
      = 0.37

# Step 4: Make prediction
predicted = 1 if score > 0 else 0  # → 1 (True)
```

### Without Logprobs (Chat Model)

```python
# Step 1: Get logprobs from API
logprobs = None  # ← API returns null

# Step 2: Extraction fails
try:
    score = get_yes_no_diff_logprobs(None)
except:
    score = 0  # ← Default fallback

# Step 3: Make prediction
predicted = 1 if score > 0 else 0  # → 0 (False)
                                    # Always 0!
```

## Why This Matters

### False Conclusion
> "Base models (68%) outperform instruction-tuned chat models (57%)"

This conclusion is **completely invalid** because:
1. Chat model never actually made predictions
2. The 57% is just the percentage of False labels in the test set
3. It's measuring label distribution, not model performance

### Actual Test Set Distribution

```python
# Test set has 100 examples
label_0_count = 57  # False claims
label_1_count = 43  # True claims

# Chat model predicts 0 for everything
accuracy = label_0_count / 100 = 0.57 (57%)

# This is pure coincidence!
```

## Proof the Chat Model Never Predicted

Let's check if chat model EVER predicted 1:

```bash
$ grep ",1," results_zero_shot_chat.csv
# No results - never predicted 1!

$ grep ",0," results_zero_shot_chat.csv | wc -l
100  # All 100 predictions are 0
```

Compare to base model:

```bash
$ grep ",1," results_zero_shot_base.csv | wc -l
46  # Predicted 1 on 46 examples

$ grep ",0," results_zero_shot_base.csv | wc -l
54  # Predicted 0 on 54 examples
```

## Conclusion

The base vs chat comparison is **fundamentally invalid** because:

✅ **Base model**: Real predictions using logprobs (68% accuracy)
❌ **Chat model**: No predictions - all defaults to 0 (57% is label distribution)

To properly compare these models, you need an API that returns logprobs for both endpoints.
