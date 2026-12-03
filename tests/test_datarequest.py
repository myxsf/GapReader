"""Checks of the missing-data request: every strategy ends with the actual field's answer, minimal evidence is no larger
than what pulling discloses, the cut cells match the minimum-cut size, and the GapReader protocol takes at most two
rounds. Also runs on the two example images.

usage: python -m pytest tests
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gapreader import datarequest as DR, gapcheck as G, image as IM  # noqa: E402


def smooth_field(rng, H, W):
    return ndi.gaussian_filter(rng.random((H, W)), 1.5)


def open_questions(rng, n=300):
    edges = [0.35, 0.45, 0.55, 0.65]
    out = []
    while len(out) < n:
        F = smooth_field(rng, int(rng.integers(8, 20)), int(rng.integers(8, 20)))
        lo, hi = np.percentile(F, [10, 90])
        F = 0.3 + 0.4 * (F - lo) / max(hi - lo, 1e-9)
        K = G.classify(F, edges)
        cells = [tuple(map(int, p)) for p in np.argwhere(K >= 0)]
        a, b = [cells[i] for i in rng.choice(len(cells), 2, replace=False)]
        rel = 'gt' if rng.random() < 0.5 else 'le'
        T = float(rng.choice([0.4, 0.5, 0.6]))
        for claim in (dict(kind='conn', rel=rel, T=T, a=a, b=b), dict(kind='closed', rel=rel, T=T, a=a)):
            C, _ = G.certain_possible(K, edges, T, rel)
            if claim['kind'] == 'closed' and not C[a]:
                continue
            if G.decide(K, edges, claim) == 'U':
                out.append((F, K, edges, claim))
    return out


def test_strategies_reach_the_actual_answer():
    rng = np.random.default_rng(0)
    for F, K, edges, claim in open_questions(rng):
        want = G.VERDICT['T' if G.truth(F, claim) else 'F']
        prov = DR.FieldProvider(F)
        pl, ps, st = DR.pull(K, edges, claim, prov), DR.push(K, edges, claim, prov), DR.settle(K, edges, claim, prov)
        assert pl.verdict == ps.verdict == st.verdict == want
        assert ps.rounds == 1 and st.rounds <= 2
        assert ps.n_cells <= pl.n_cells
        assert st.searched == (st.route == 'pull+push')
        assert all(bit == bool(G.sat(F, T, claim['rel'])[q]) for T, q, bit in pl.cells)


def test_cut_cells_match_min_cut():
    rng = np.random.default_rng(1)
    checked = 0
    for F, K, edges, claim in open_questions(rng, 200):
        if G.truth(F, claim) != (claim['kind'] == 'closed'):
            continue  # the atom is false: settled by a cut
        kind = 'conn' if claim['kind'] == 'conn' else 'open'
        a, b = G._landmarks(claim)
        C, P = G.certain_possible(K, edges, claim['T'], claim['rel'])
        M = G.sat(F, claim['T'], claim['rel']) & P
        cut = DR.min_cut_cells(P, P & ~C & ~M, a, kind, b)
        assert len(cut) == DR.min_cut(P, P & ~C & ~M, a, kind, b)
        Pk = P.copy()
        for q in cut:
            Pk[q] = False
        assert not G.atom(kind, Pk, a, b)
        checked += 1
    assert checked > 20


def test_examples():
    for name, route in (('pm25_0000', 'pull'), ('z500_0032', 'pull+push')):
        item, layout, K = IM.load_item(ROOT / 'examples' / 'data' / f'{name}.json', 'coarse')
        _, rlayout, Kr = IM.load_item(ROOT / 'examples' / 'data' / f'{name}.json', 'refined')
        claim = dict(kind='conn', rel=item['rel'], T=float(item['T']), a=tuple(item['a']), b=tuple(item['b']))
        assert G.verdict(K, layout['edges'], claim) == 'NotEnoughInfo'
        assert G.verdict(Kr, rlayout['edges'], claim) == ('Supported' if item['truth'] else 'Refuted')
        ex = DR.settle(K, layout['edges'], claim, DR.FieldProvider.from_classes(Kr, rlayout['edges']))
        assert ex.route == route and ex.verdict == ('Supported' if item['truth'] else 'Refuted')


def test_area_and_merge():
    rng = np.random.default_rng(2)
    edges = [0.35, 0.45, 0.55, 0.65]
    n = 0
    while n < 100:
        F = smooth_field(rng, 12, 12)
        lo, hi = np.percentile(F, [10, 90])
        F = 0.3 + 0.4 * (F - lo) / max(hi - lo, 1e-9)
        K = G.classify(F, edges)
        cells = [tuple(map(int, p)) for p in np.argwhere(K >= 0)]
        a, b = [cells[i] for i in rng.choice(len(cells), 2, replace=False)]
        prov = DR.FieldProvider(F)
        area = dict(kind='area', rel='gt', T=0.5, a=a, s=20)
        merge = dict(kind='merge', rel='gt', T=(0.4, 0.6), a=a, b=b)
        if G.decide(K, edges, area) == 'U':
            want = 'Supported' if G.truth(F, area) else 'Refuted'
            assert DR.area_pull(K, edges, area, prov)[0] == want and DR.area_push(K, edges, area, prov)[0] == want
            n += 1
        if G.decide(K, edges, merge) == 'U':
            want = 'Supported' if G.truth(F, merge) else 'Refuted'
            assert DR.merge_pull(K, edges, merge, prov)[0] == want and DR.merge_push(K, edges, merge, prov)[0] == want
            n += 1
