"""Exhaustive check of GapCheck on small random maps.

For each map, every consistent field is represented by choosing, for each cell, one value in each piece of its class
interval cut by the question's thresholds; the answers over all these fields give the exact verdict, which must equal
GapCheck's decision. Evidence must verify (also after a JSON round trip), altered evidence cards must be rejected, and the
witness fields of open questions must render like the map and answer yes and no. Both relations and all four question
kinds are covered, including merge-level questions with both thresholds in one class and in different classes.

usage: python -m pytest tests   or   python tests/test_gapcheck.py
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gapreader import gapcheck as G  # noqa: E402


def pieces(lo, hi, Ts):
    """One representative value for each piece of the interval (lo, hi] cut at the thresholds Ts."""
    cuts = sorted({lo, hi, *[T for T in Ts if lo < T < hi]})
    out = []
    for x, y in zip(cuts, cuts[1:]):
        if np.isinf(x) and np.isinf(y):
            out.append(0.0)
        elif np.isinf(x):
            out.append(y - 0.05)
        elif np.isinf(y):
            out.append(x + 0.05)
        else:
            out.append((x + y) / 2)
    return out


def exact(K, edges, claim, Ts):
    """The image's answer by enumerating every consistent field."""
    e = np.concatenate([[-np.inf], np.asarray(edges, float), [np.inf]])
    opts = [[np.nan] if K[p] < 0 else pieces(e[K[p]], e[K[p] + 1], Ts) for p in np.ndindex(K.shape)]
    vals = set()
    for choice in itertools.product(*opts):
        vals.add(bool(G.truth(np.array(choice).reshape(K.shape), claim)))
        if len(vals) == 2:
            return 'NotEnoughInfo'
    return 'Supported' if vals == {True} else 'Refuted'


def tamper(card, rng):
    """Altered copies of a card (verdict, an atom value, a path, set or region cell removed); each must be rejected."""
    out = []
    for v in ('Supported', 'Refuted', 'NotEnoughInfo'):
        if v != card['verdict']:
            out.append(dict(card, verdict=v))
    for tag, at in card['atoms'].items():
        for v in ('T', 'F', 'U'):
            if v != at['value']:
                out.append(dict(card, atoms=dict(card['atoms'], **{tag: dict(at, value=v)})))
        pos = at.get('pos') or {}
        if pos.get('path') and len(pos['path']) > 2:
            P = pos['path']
            i = int(rng.integers(1, len(P) - 1))
            out.append(dict(card, atoms=dict(card['atoms'], **{tag: dict(at, pos=dict(pos, path=P[:i] + P[i + 1:]))})))
        if pos.get('set') and len(pos['set']) > 1:
            W = pos['set']
            i = int(rng.integers(1, len(W)))
            out.append(dict(card, atoms=dict(card['atoms'], **{tag: dict(at, pos=dict(pos, set=W[:i] + W[i + 1:]))})))
        R = at.get('closed')
        if R and len(R) > 1:
            j = int(rng.integers(len(R)))
            out.append(dict(card, atoms=dict(card['atoms'], **{tag: dict(at, closed=R[:j] + R[j + 1:])})))
    return out


def run(trials=400, seed=1):
    rng = np.random.default_rng(seed)
    n = bad = tam = tam_rej = wit = wit_ok = 0
    for trial in range(trials):
        H, W = rng.integers(3, 5), rng.integers(3, 5)
        edges = [0.3, 0.6]
        F = rng.random((H, W))
        F[rng.random((H, W)) < 0.1] = np.nan
        K = G.classify(F, edges)
        rel = 'gt' if trial % 2 == 0 else 'le'
        known = [tuple(map(int, p)) for p in np.argwhere(K >= 0)]
        if len(known) < 3:
            continue
        a, b = [known[i] for i in rng.choice(len(known), 2, replace=False)]
        for claim in [dict(kind='conn', rel=rel, T=0.45, a=a, b=b), dict(kind='conn', rel=rel, T=0.6, a=a, b=b),
                      dict(kind='closed', rel=rel, T=0.45, a=a), dict(kind='area', rel=rel, T=0.45, a=a, s=3),
                      dict(kind='merge', rel=rel, T=(0.4, 0.5), a=a, b=b),
                      dict(kind='merge', rel=rel, T=(0.2, 0.45), a=a, b=b)]:
            Ts = list(claim['T']) if claim['kind'] == 'merge' else [claim['T']]
            if claim['kind'] == 'closed' and not G.certain_possible(K, edges, claim['T'], rel)[0][a]:
                continue  # closed questions are asked only about landmarks in certain cells
            want, got = exact(K, edges, claim, Ts), G.verdict(K, edges, claim)
            n += 1
            bad += want != got
            card = json.loads(json.dumps(G.evidence(K, edges, claim)))
            bad += not G.verify(K, edges, claim, card)
            for alt in tamper(card, rng):
                tam += 1
                tam_rej += not G.verify(K, edges, claim, json.loads(json.dumps(alt)))
            if got == 'NotEnoughInfo':
                f_yes, f_no = G.witnesses(K, edges, claim)
                wit += 1
                wit_ok += bool((G.classify(f_yes, edges) == K).all() and (G.classify(f_no, edges) == K).all()
                               and G.truth(f_yes, claim) and not G.truth(f_no, claim))
    return dict(questions=n, wrong=bad, tampered=tam, rejected=tam_rej, witnesses=wit, witnesses_ok=wit_ok)


def test_exhaustive():
    r = run()
    assert r['questions'] > 1000
    assert r['wrong'] == 0
    assert r['tampered'] == r['rejected']
    assert r['witnesses'] == r['witnesses_ok']


def test_threshold_on_class_edge_is_never_open():
    rng = np.random.default_rng(3)
    edges = [0.3, 0.6]
    for _ in range(200):
        K = G.classify(rng.random((6, 6)), edges)
        for T in edges:
            for rel in ('gt', 'le'):
                C, P = G.certain_possible(K, edges, T, rel)
                assert (C == P).all()


if __name__ == '__main__':
    print(run())
    test_threshold_on_class_edge_is_never_open()
    print('all passed')
