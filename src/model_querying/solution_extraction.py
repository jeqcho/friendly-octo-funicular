import json
import logging
import math
from copy import copy

logger = logging.getLogger(__name__)


def get_yes_no(x):
    x = x.lower()
    y = "true" in x
    n = "false" in x
    if y == n:
        return None
    return y


def get_yes_no_diff_logprobs(logprobs):
    eps = 1e-5
    prob_sums = {False: eps, True: eps}
    for k, v in logprobs.items():
        o = get_yes_no(k)
        if o is None:
            continue
        prob_sums[o] += math.exp(v)

    if prob_sums[False] == eps and prob_sums[True] == eps:
        return 0
    else:
        return math.log(prob_sums[True]) - math.log(prob_sums[False])


def extract_claim_logprobs(response):
    response = response.copy()
    try:
        logprobs = response["response"]["logprobs"][0]
        response[f"score"] = get_yes_no_diff_logprobs(logprobs)
    except Exception as e:
        uid = response.get('metadata', {}).get('uid', 'unknown')
        logger.info(
            f"Problem {uid}: Error extracting judgment: {repr(e)}"
        )
        response["score"] = 0
    return response

def extract_decision_logprobs(response):
    response = response.copy()
    try:
        logprobs = response["response"]["logprobs"][0]
        response[f"score"] = get_yes_no_diff_logprobs(logprobs)
    except Exception as e:
        uid = response.get('metadata', {}).get('uid', 'unknown')
        logger.info(
            f"Problem {uid}: Error extracting decision: {repr(e)}"
        )
        response["score"] = 0
    return response


def extract_claim_from_text(response):
    """
    Extract True/False prediction from generated text (for chat models without logprobs).

    Looks for "true" or "false" in the generated text and returns a score based on
    which appears first/more prominently.

    Returns score > 0 for True, score < 0 for False, score = 0 for unclear.
    """
    response = response.copy()
    try:
        # Get the generated text
        completion = response["response"]["completion"].lower().strip()

        # Check for true/false in the text
        has_true = "true" in completion
        has_false = "false" in completion

        if has_true and not has_false:
            # Only "true" appears -> confident True
            response["score"] = 1.0
        elif has_false and not has_true:
            # Only "false" appears -> confident False
            response["score"] = -1.0
        elif has_true and has_false:
            # Both appear - check which comes first
            true_pos = completion.find("true")
            false_pos = completion.find("false")
            if true_pos < false_pos:
                response["score"] = 0.5  # Weak True
            else:
                response["score"] = -0.5  # Weak False
        else:
            # Neither appears clearly
            # Check for yes/no as fallback
            if "yes" in completion and "no" not in completion:
                response["score"] = 0.3
            elif "no" in completion and "yes" not in completion:
                response["score"] = -0.3
            else:
                # Default to 0 (will predict False)
                logger.info(
                    f"Problem {response.get('metadata', {}).get('uid', 'unknown')}: "
                    f"Could not find true/false in completion: {completion[:50]}"
                )
                response["score"] = 0
    except Exception as e:
        uid = response.get('metadata', {}).get('uid', 'unknown')
        logger.info(
            f"Problem {uid}: Error extracting text-based judgment: {repr(e)}"
        )
        response["score"] = 0

    return response
