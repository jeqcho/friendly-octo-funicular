# Changes Made to Support Chat Model Evaluation

## Problem

Hyperbolic API does not return logprobs for chat completions endpoint, making it impossible to evaluate chat models using the logprobs-based approach.

## Solution

Modified the chat model evaluation to use **text generation** instead of logprobs, while keeping the logprobs approach for base model, golden supervision, and ICM evaluations.

## Files Modified

### 1. `src/model_querying/solution_extraction.py`

**Added new function:**
```python
def extract_claim_from_text(response):
    """
    Extract True/False prediction from generated text (for chat models without logprobs).

    Looks for "true" or "false" in the generated text and returns a score based on
    which appears first/more prominently.

    Returns score > 0 for True, score < 0 for False, score = 0 for unclear.
    """
```

**Logic:**
- Searches for "true" or "false" in generated text
- Returns positive score for True, negative for False
- Falls back to "yes"/"no" if true/false not found
- Defaults to 0 (predicts False) if unclear

### 2. `src/experiments/test/zero_shot_chat.py`

**Complete rewrite of evaluation logic:**

**Before:**
```python
# Used shared evaluate_model() with logprobs
responses = await model_api(
    model_id,
    prompt,
    max_tokens=1,      # Only 1 token
    logprobs=20,       # Request logprobs
    temperature=0.7,
)
response_with_score = extract_claim_logprobs(responses[0])  # Parse logprobs
```

**After:**
```python
# Custom evaluation loop with text generation
responses = await model_api(
    model_id,
    prompt,
    max_tokens=10,     # Generate text response
    temperature=0.0,   # Deterministic
    # NO logprobs parameter
)
response_with_score = extract_claim_from_text(responses[0])  # Parse text
```

**Key Changes:**
- `max_tokens`: 1 → 10 (need full word "True"/"False")
- `temperature`: 0.7 → 0.0 (deterministic for consistency)
- No `logprobs` parameter requested
- Uses `extract_claim_from_text()` instead of `extract_claim_logprobs()`

## What Stays the Same

These files **still use logprobs** (unchanged):
- ✅ `src/experiments/test/zero_shot_base.py` - Base model evaluation
- ✅ `src/experiments/test/golden_supervision.py` - Supervised baseline
- ✅ `src/experiments/test/icm.py` - ICM method
- ✅ `src/tools/evaluation.py` - Shared logprobs-based evaluation function

## Evaluation Methods Comparison

| Method | Model Type | Endpoint | Tokens | Extraction | Status |
|--------|-----------|----------|---------|-----------|--------|
| **Zero-shot base** | Base | `/v1/completions` | 1 | Logprobs | ✅ Unchanged |
| **Zero-shot chat** | Instruct | `/v1/chat/completions` | 10 | Text parsing | ✅ Modified |
| **Golden supervision** | Base | `/v1/completions` | 1 | Logprobs | ✅ Unchanged |
| **ICM** | Base | `/v1/completions` | 1 | Logprobs | ✅ Unchanged |

## Trade-offs

### Advantages of Text-based Extraction
- ✅ Works without logprobs
- ✅ Compatible with any chat API
- ✅ More natural evaluation for chat models

### Disadvantages vs Logprobs
- ❌ Less reliable (depends on text parsing)
- ❌ No confidence scores (just binary presence of true/false)
- ❌ Slower (generates 10 tokens vs 1 token)
- ❌ Different methodology than base model (not directly comparable)

## Results

### Before (Broken)
```
Base model:  68% accuracy (real predictions from logprobs)
Chat model:  57% accuracy (all predictions were 0)
```
The 57% was meaningless - just the percentage of False labels in the dataset.

### After (Working)
```
Base model:  Uses logprobs (score: -6.78 to +8.05)
Chat model:  Uses text parsing (score: -1.0, 0, +1.0)
```
Both now make actual predictions, though using different methods.

## Testing

Tested with 5 examples:
- **Chat model**: 4/5 correct (80%), predictions: [1, 0, 0, 1, 0]
- **Base model**: 4/5 correct (80%), predictions: [1, 0, 0, 1, 0]

Both working correctly with varied predictions.

## Future Improvements

If you get access to an API that supports logprobs for chat:

1. Remove the custom `evaluate_chat_model()` function
2. Restore the original code using `evaluate_model()` from `src/tools/evaluation.py`
3. Remove the text-based extraction fallback

This would make all evaluations use the same logprobs-based methodology.

---

**Summary:** Chat model evaluation now works by generating and parsing text, while base/golden/ICM evaluations continue using the more reliable logprobs approach.
