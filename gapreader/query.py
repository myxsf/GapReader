"""GapReader stage 1: query writing (paper, Sec. IV-A).

The MLLM sees the published image and the analyst's request and translates the request into a structured query; this
is the only step left to the model. The prompt is the one used in the evaluation (517 free-text requests per model).
The landmarks are the marked cells A and B of the image, so the query names the question kind, the threshold and the
relation.
"""
import json
import re

from . import llm

CLAIM = {'connected': 'conn', 'closed': 'closed'}
REL = {'above': 'gt', 'at_or_below': 'le'}


def prompt(request, quantity, units='', markers='A and B'):
    """The query-writing prompt. markers: 'A and B' (two marked locations) or 'A' (one)."""
    units = f' in {units}' if units else ''
    return (f"This image shows {quantity}{units}, drawn with a binned colormap; the legend gives the value range of each colour. "
            f"{'One location is' if markers == 'A' else 'Two locations are'} marked ({markers}). "
            f"A colleague asks: \"{request}\"\n"
            "Turn the question into one call of the checker check_claim(claim, T, rel): claim is \"connected\" (A and B lie in one "
            "connected region where the condition holds) or \"closed\" (the region around A where the condition holds does not reach "
            "the edge of the map); T is the threshold as a number in the legend's units; rel is \"above\" (value > T) or "
            "\"at_or_below\" (value <= T). Reply with the JSON object only, for example "
            "{\"claim\": \"connected\", \"T\": 42, \"rel\": \"above\"}.")


def parse(reply):
    """The last JSON object of a reply as dict(claim, T, rel); None if there is none. T is None if not a number."""
    if not reply:
        return None
    text = re.sub(r'<\|(begin|end)_of_box\|>', '', reply)
    for s in reversed(re.findall(r'\{[^{}]*\}', text, re.S)):
        try:
            o = json.loads(s)
        except Exception:
            try:
                o = json.loads(s.replace("'", '"'))
            except Exception:
                continue
        try:
            T = float(o.get('T'))
        except Exception:
            T = None
        return dict(claim=str(o.get('claim', '')).strip().lower(), T=T, rel=str(o.get('rel', '')).strip().lower())
    return None


def to_claim(call, landmarks):
    """A GapCheck claim from a parsed call and the image's landmarks {'A': (row, col), 'B': (row, col)}; None if the
    call is invalid (unknown kind or relation, missing threshold, or a connected call with one landmark)."""
    if not call or call['T'] is None or call['claim'] not in CLAIM or call['rel'] not in REL:
        return None
    kind = CLAIM[call['claim']]
    if kind == 'conn' and 'B' not in landmarks:
        return None
    claim = dict(kind=kind, rel=REL[call['rel']], T=call['T'], a=tuple(landmarks['A']))
    if kind == 'conn':
        claim['b'] = tuple(landmarks['B'])
    return claim


def write_query(png_bytes, request, quantity, units='', markers='A and B', max_tokens=512, **llm_kw):
    """Ask the MLLM for a query. Returns (raw reply, parsed call or None)."""
    reply = llm.chat([llm.image_message(png_bytes, prompt(request, quantity, units, markers))], max_tokens, **llm_kw)
    return reply, parse(reply)
