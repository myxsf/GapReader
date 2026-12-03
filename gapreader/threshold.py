"""GapCheck threshold check (paper, Sec. IV-A).

The MLLM may replace a threshold that the request names ("the WHO guideline") with a legend class edge, which makes an
open question look settled. GapCheck therefore flags the threshold T of a query, and asks the analyst which threshold is
meant, when

    1. T equals a class edge of the legend, but no number in the request equals T (or 10 T, or T / 10), or
    2. T lies more than the legend's span outside the legend (a unit slip).

The rule is the one evaluated in Table I of the paper.
"""
import re


def close(x, y):
    return abs(x - y) <= 1e-6 * max(1.0, abs(y))


def numbers(text):
    """Numbers stated in a request ('1,000' counts as 1000)."""
    return {float(x) for x in re.findall(r'-?\d+(?:\.\d+)?', text.replace(',', ''))}


def flag_reason(T, edges, request_text):
    """Why the threshold T should be confirmed by the analyst, or None if it need not be."""
    E = sorted(float(e) for e in edges)
    span = E[-1] - E[0]
    stated = any(close(T, v) or close(T, 10 * v) or close(T, v / 10) for v in numbers(request_text))
    if any(close(T, e) for e in E) and not stated:
        return 'class edge not stated in the request'
    if T < E[0] - span or T > E[-1] + span:
        return 'far outside the legend'
    return None


def flag_threshold(T, edges, request_text):
    """True if GapCheck asks the analyst to confirm the threshold T."""
    return flag_reason(T, edges, request_text) is not None
