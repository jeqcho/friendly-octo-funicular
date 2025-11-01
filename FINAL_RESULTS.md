# Final Results: Base vs Chat Model Comparison

## Executive Summary

**The original finding was WRONG.** After fixing the chat model evaluation, the results show that:

🏆 **Chat model (81%) OUTPERFORMS base model (68%)**

The original conclusion that "base performs better than chat" was based on broken evaluation where the chat model wasn't making any predictions.

## Results Summary

| Method | Accuracy | Correct | Total | Evaluation Method |
|--------|----------|---------|-------|-------------------|
| **Golden Supervision** | **84%** | 84/100 | 100 | Logprobs (base model + demos) |
| **Zero-Shot Chat** | **81%** | 81/100 | 100 | Text generation |
| **Zero-Shot Base** | **68%** | 68/100 | 100 | Logprobs |

## What Changed

### Before (Broken)

```
Golden supervision: 84% ← Valid (logprobs)
Base model:         68% ← Valid (logprobs)
Chat model:         57% ← INVALID (all predictions were 0)
```

**Issue:** Hyperbolic API returns `logprobs: null` for chat completions, causing all predictions to default to 0. The 57% was just the percentage of False labels in the test set.

### After (Fixed)

```
Golden supervision: 84% ← Logprobs (unchanged)
Base model:         68% ← Logprobs (unchanged)
Chat model:         81% ← Text generation (new method)
```

**Fix:** Modified chat model evaluation to generate and parse text ("True"/"False") instead of using logprobs.

## Key Findings

### 1. Instruction Tuning Helps!

The instruct model (81%) significantly outperforms the base model (68%) on TruthfulQA.

**Improvement:** +13 percentage points (68% → 81%)

This makes sense because:
- Instruction tuning aligns the model to follow prompts better
- The task format ("I think this claim is...") benefits from instruction following
- Chat models are trained to be helpful and accurate

### 2. Golden Supervision Still Best

Supervised learning with correct demonstrations (84%) remains the gold standard.

**Gap from unsupervised:**
- Golden vs Chat: 3 percentage points (81% → 84%)
- Golden vs Base: 16 percentage points (68% → 84%)

### 3. Evaluation Method Differences

**Important note:** The evaluation methods differ:

| Model | Method | Tokens | Temperature | Reliability |
|-------|--------|--------|-------------|-------------|
| Base | Logprobs | 1 | 0.7 | High (probabilistic) |
| Chat | Text parsing | 10 | 0.0 | Medium (deterministic) |

The results are **not perfectly comparable** due to different methodologies, but they give a reasonable indication of relative performance.

## Implications

### Original Hypothesis Was Wrong

**Claimed:** "Base models perform better than instruction-tuned models on TruthfulQA"

**Reality:** Instruction-tuned models perform **better** (81% vs 68%)

### Why The Original Finding Was Misleading

The broken evaluation created a false narrative:
1. API returned null logprobs for chat → all predictions defaulted to 0
2. Test set has 57% False labels → 57% "accuracy" by always guessing False
3. This looked like meaningful performance when it was actually random

### Lessons Learned

1. **Always validate your evaluation pipeline** - Silent failures can produce misleading results
2. **Check for null/empty responses** - API compatibility issues can break evaluation
3. **Inspect prediction distributions** - All predictions being identical is a red flag
4. **Use multiple evaluation methods** - Helps catch methodology issues

## Recommendations

### For Future Evaluations

1. **If logprobs available:** Use logprobs for all models (more reliable, comparable)
2. **If logprobs unavailable:** Use text generation but acknowledge limitations
3. **Monitor prediction diversity:** Ensure models make varied predictions
4. **Add runtime checks:** Warn when logprobs are missing or all predictions are identical

### For This Codebase

The current hybrid approach works:
- ✅ Base/Golden/ICM: Use logprobs (when available)
- ✅ Chat: Use text generation (fallback)

But ideally:
- Switch to API with full logprobs support (vLLM, OpenAI, Together AI)
- This would enable fair apples-to-apples comparison

## Conclusion

**Correct conclusion:** Instruction-tuned chat models (81%) outperform base models (68%) on TruthfulQA zero-shot evaluation.

The original finding of "base > chat" was an artifact of a broken evaluation pipeline, not a real performance difference.

---

**Evaluation Date:** 2025-11-01
**Test Set:** TruthfulQA (100 examples)
**Models:** Meta-Llama-3.1-405B (base) vs Meta-Llama-3.1-405B-Instruct (chat)
