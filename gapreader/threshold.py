"""Missing-data request protocols: pull, push (minimal evidence), and pull-then-push (Sec. IV-C)."""

import re


def close(x, y):
    return abs(x - y) <= 1e-6 * max(1.0, abs(y))


def numbers(text):
    """Numbers stated in a request ('1,000' counts as 1000)."""
    return {float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))}


def flag_reason(T, edges, request_text):
    """Why the threshold T should be confirmed by the analyst, or None if it need not be."""
    E = sorted(float(e) for e in edges)
    span = E[-1] - E[0]
    stated = any(close(T, v) or close(T, 10 * v) or close(T, v / 10) for v in numbers(request_text))
    if any(close(T, e) for e in E) and not stated:
        return "class edge not stated in the request"
    if T < E[0] - span or T > E[-1] + span:
        return "far outside the legend"
    return None


def flag_threshold(T, edges, request_text):
    """True if GapCheck asks the analyst to confirm the threshold T."""
    return flag_reason(T, edges, request_text) is not None
