"""GapCheck: exact answerability decision for threshold questions on colour-mapped scalar fields (paper, Sec. IV-B).

A published image assigns every grid cell to a legend class k, which states only that the cell's value lies in the
interval (e_k, e_k+1]. For a threshold T and a relation rel ('gt': the region where f > T; 'le': the region where
f <= T), a cell is

    certain   if its whole class interval lies in the region,
    possible  if part of its class interval does.

Every field consistent with the image has a region S with  certain <= S <= possible, and every such S is the region of
some consistent field, because the cells in  possible \\ certain  can be placed on either side of T independently.

Question kinds (a claim is a dict; landmarks are (row, col) cells of the grid):

    conn     dict(kind='conn',   rel, T, a, b)         A and B lie in one edge-connected part of the region
    closed   dict(kind='closed', rel, T, a)            the part around A does not reach the map border
    area     dict(kind='area',   rel, T, a, s)         the part around A has at least s cells
    merge    dict(kind='merge',  rel, T=(T1, T2), a, b) A and B are joined at the wider threshold and separated at the
                                                         narrower one (their merge level lies between T1 and T2)

Decision rule. Connectivity, reaching the border and component size are monotone: adding cells to the region never
makes them false. A monotone atom is therefore true for every consistent field iff it holds on the certain cells, false
for every consistent field iff it fails on the possible cells, and open otherwise. Negation (closed) and conjunction
(merge) follow three-valued logic, which is exact here. The check is linear in the number of cells.

Evidence refers only to cells of the image, so an analyst can verify it without the data:

    yes (monotone atom)   a path of certain cells (conn: A to B; open: A to the border) or a connected set of s
                          certain cells around A (area)
    no  (monotone atom)   a closed region of possible cells around A that no possible cell borders from outside
    open                  both, one level looser: a possible path or set, and the closed region of certain cells

verify() re-checks a verdict and its evidence against the image alone; witnesses() builds two fields that render to the
image and give opposite answers to an open question.
"""
from collections import deque

import numpy as np
from scipy import ndimage as ndi

S4 = ndi.generate_binary_structure(2, 1)
N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
VERDICT = {'T': 'Supported', 'F': 'Refuted', 'U': 'NotEnoughInfo'}
KINDS = ('conn', 'closed', 'area', 'merge')


# ------------------------------------------------------------------ certain and possible cells
def bounds(K, edges, T, rel):
    """Class interval (lo, hi] of every cell (NaN where there is no data) and the certain / possible cells at T.

    K: integer class grid (class k covers (edges[k-1], edges[k]]; negative = no data). edges: the legend's class edges.
    """
    e = np.concatenate([[-np.inf], np.asarray(edges, float), [np.inf]])
    k = np.maximum(K, 0)
    known = K >= 0
    lo = np.where(known, e[k], np.nan)
    hi = np.where(known, e[k + 1], np.nan)
    with np.errstate(invalid='ignore'):
        if rel == 'gt':
            C, P = lo >= T, hi > T
        else:
            C, P = hi <= T, lo < T
    return lo, hi, C & known, P & known


def certain_possible(K, edges, T, rel):
    """(certain, possible) boolean grids at threshold T."""
    _, _, C, P = bounds(K, edges, T, rel)
    return C, P


def classify(F, edges):
    """Class grid of a field under a legend (the image a field renders to); -2 where the field has no value."""
    k = np.searchsorted(np.asarray(edges, float), F, side='left')
    return np.where(np.isfinite(F), k, -2)


def sat(F, T, rel):
    """The region of an actual field at T."""
    with np.errstate(invalid='ignore'):
        return np.isfinite(F) & ((F > T) if rel == 'gt' else (F <= T))


# ------------------------------------------------------------------ atoms and three-valued logic
def component(S, a):
    """The edge-connected component of S that contains a (empty if a is not in S)."""
    if not S[a]:
        return np.zeros_like(S)
    lab, _ = ndi.label(S, S4)
    return lab == lab[a]


def touches_edge(M):
    return bool(M[0].any() or M[-1].any() or M[:, 0].any() or M[:, -1].any())


def atom(kind, S, a, b=None, s=None):
    """A monotone atom on the region S: 'conn' (a and b connected), 'open' (a's part reaches the border), 'area'."""
    c = component(S, a)
    if kind == 'conn':
        return bool(c[b])
    if kind == 'open':
        return touches_edge(c)
    if kind == 'area':
        return int(c.sum()) >= s
    raise ValueError(kind)


def tv_atom(kind, C, P, **kw):
    """Three-valued value of a monotone atom: 'T' on the certain cells, 'F' if it fails on the possible cells, else 'U'."""
    if atom(kind, C, **kw):
        return 'T'
    if not atom(kind, P, **kw):
        return 'F'
    return 'U'


def tv_not(v):
    return {'T': 'F', 'F': 'T', 'U': 'U'}[v]


def tv_and(x, y):
    if 'F' in (x, y):
        return 'F'
    return 'T' if x == y == 'T' else 'U'


def wide_narrow(T1, T2, rel):
    """The two thresholds of a merge-level question, the one with the larger region first."""
    return (min(T1, T2), max(T1, T2)) if rel == 'gt' else (max(T1, T2), min(T1, T2))


def _landmarks(claim):
    a = tuple(claim['a'])
    b = tuple(claim['b']) if 'b' in claim else None
    return a, b


# ------------------------------------------------------------------ decision
def decide(K, edges, claim):
    """Three-valued answer of the image to a question: 'T' (yes), 'F' (no) or 'U' (open)."""
    rel = claim['rel']
    a, b = _landmarks(claim)
    if claim['kind'] == 'merge':
        Tw, Tn = wide_narrow(*claim['T'], rel)
        _, _, Cw, Pw = bounds(K, edges, Tw, rel)
        _, _, Cn, Pn = bounds(K, edges, Tn, rel)
        return tv_and(tv_atom('conn', Cw, Pw, a=a, b=b), tv_not(tv_atom('conn', Cn, Pn, a=a, b=b)))
    _, _, C, P = bounds(K, edges, claim['T'], rel)
    if claim['kind'] == 'conn':
        return tv_atom('conn', C, P, a=a, b=b)
    if claim['kind'] == 'closed':
        return tv_not(tv_atom('open', C, P, a=a))
    if claim['kind'] == 'area':
        return tv_atom('area', C, P, a=a, s=claim['s'])
    raise ValueError(claim['kind'])


def verdict(K, edges, claim):
    """'Supported', 'Refuted' or 'NotEnoughInfo'."""
    return VERDICT[decide(K, edges, claim)]


def truth(F, claim):
    """The answer on an actual field (two-valued)."""
    rel = claim['rel']
    a, b = _landmarks(claim)
    if claim['kind'] == 'merge':
        Tw, Tn = wide_narrow(*claim['T'], rel)
        return atom('conn', sat(F, Tw, rel), a, b) and not atom('conn', sat(F, Tn, rel), a, b)
    S = sat(F, claim['T'], rel)
    if claim['kind'] == 'conn':
        return atom('conn', S, a, b)
    if claim['kind'] == 'closed':
        return not atom('open', S, a)
    if claim['kind'] == 'area':
        return atom('area', S, a, s=claim['s'])
    raise ValueError(claim['kind'])


# ------------------------------------------------------------------ evidence
def inside(p, M):
    return 0 <= p[0] < M.shape[0] and 0 <= p[1] < M.shape[1]


def on_edge(p, M):
    return p[0] in (0, M.shape[0] - 1) or p[1] in (0, M.shape[1] - 1)


def bfs(M, a, goal):
    """Shortest path in M from a to the first cell p with goal(p); None if there is none."""
    if not M[a]:
        return None
    prev = {a: None}
    q = deque([a])
    while q:
        p = q.popleft()
        if goal(p):
            out = [p]
            while prev[out[-1]] is not None:
                out.append(prev[out[-1]])
            return out[::-1]
        for d in N4:
            n = (p[0] + d[0], p[1] + d[1])
            if inside(n, M) and M[n] and n not in prev:
                prev[n] = p
                q.append(n)
    return None


def grow(M, a, s):
    """The first s cells of a breadth-first search from a in M: a connected set containing a."""
    seen = [a]
    got = {a}
    q = deque([a])
    while q and len(seen) < s:
        p = q.popleft()
        for d in N4:
            n = (p[0] + d[0], p[1] + d[1])
            if inside(n, M) and M[n] and n not in got and len(seen) < s:
                got.add(n)
                seen.append(n)
                q.append(n)
    return seen


def region(M, a):
    """Cells of the component of M around a, sorted."""
    return sorted(map(tuple, np.argwhere(component(M, a)).tolist()))


def atom_evidence(kind, C, P, v, a, b=None, s=None):
    """Evidence for a monotone atom with three-valued value v: a positive witness (in C if 'T', in P if 'U') and/or a
    closed region (in P if 'F', in C if 'U')."""
    def pos(M):
        if kind == 'conn':
            return dict(path=bfs(M, a, lambda p: p == b))
        if kind == 'open':
            return dict(path=bfs(M, a, lambda p: on_edge(p, M)))
        if kind == 'area':
            return dict(set=grow(M, a, s))

    ev = {}
    if v == 'T':
        ev['pos'] = pos(C)
    if v == 'F':
        ev['closed'] = region(P, a)
    if v == 'U':
        ev['pos'] = pos(P)
        ev['closed'] = region(C, a)
    return ev


ATOM_OF = {'conn': 'conn', 'closed': 'open', 'area': 'area'}


def evidence(K, edges, claim):
    """Verdict with evidence (an evidence card). The card is plain JSON data and can be checked with verify()."""
    v = decide(K, edges, claim)
    rel = claim['rel']
    a, b = _landmarks(claim)
    if claim['kind'] == 'merge':
        Tw, Tn = wide_narrow(*claim['T'], rel)
        out = {}
        for tag, T in (('wide', Tw), ('narrow', Tn)):
            _, _, C, P = bounds(K, edges, T, rel)
            va = tv_atom('conn', C, P, a=a, b=b)
            out[tag] = dict(value=va, **atom_evidence('conn', C, P, va, a, b))
        return dict(verdict=VERDICT[v], atoms=out)
    _, _, C, P = bounds(K, edges, claim['T'], rel)
    kind = ATOM_OF[claim['kind']]
    va = tv_atom(kind, C, P, a=a, b=b, s=claim.get('s'))
    return dict(verdict=VERDICT[v], atoms={'main': dict(value=va, **atom_evidence(kind, C, P, va, a, b, claim.get('s')))})


# ------------------------------------------------------------------ verification
def closed_ok(R, M, a, prop_fails):
    """R: the region of M-cells around a (empty if a is not in M), closed in M (no M-cell borders it), on which the
    atom fails."""
    R = set(map(tuple, R))
    if (M[a] and a not in R) or (not M[a] and R):
        return False
    if not all(inside(p, M) and M[p] for p in R):
        return False
    border = {(p[0] + d[0], p[1] + d[1]) for p in R for d in N4} - R
    if any(inside(n, M) and M[n] for n in border):
        return False
    return prop_fails(R)


def path_ok(path, M, a, goal):
    path = [tuple(p) for p in (path or [])]
    return bool(path) and path[0] == a and goal(path[-1]) and all(inside(p, M) and M[p] for p in path) and \
        all(abs(p[0] - q[0]) + abs(p[1] - q[1]) == 1 for p, q in zip(path, path[1:]))


def set_ok(W, M, a, s):
    W = [tuple(p) for p in (W or [])]
    Ws = set(W)
    if len(Ws) < s or a not in Ws or not all(inside(p, M) and M[p] for p in W):
        return False
    seen = {a}
    q = deque([a])
    while q:
        p = q.popleft()
        for d in N4:
            n = (p[0] + d[0], p[1] + d[1])
            if n in Ws and n not in seen:
                seen.add(n)
                q.append(n)
    return len(seen) == len(Ws)


def atom_ok(kind, ev, C, P, a, b=None, s=None):
    """Check an atom's evidence against C and P; returns the value it proves, or None if it proves nothing."""
    def pos_ok(M):
        e = ev.get('pos') or {}
        if kind == 'conn':
            return path_ok(e.get('path'), M, a, lambda p: p == b)
        if kind == 'open':
            return path_ok(e.get('path'), M, a, lambda p: on_edge(p, M))
        if kind == 'area':
            return set_ok(e.get('set'), M, a, s)

    def neg_ok(M):
        R = ev.get('closed')
        if R is None:
            return False
        if kind == 'conn':
            return closed_ok(R, M, a, lambda R: b not in R)
        if kind == 'open':
            return closed_ok(R, M, a, lambda R: not any(on_edge(p, M) for p in R))
        if kind == 'area':
            return closed_ok(R, M, a, lambda R: len(R) < s)

    v = ev.get('value')
    if v == 'T':
        return 'T' if pos_ok(C) else None
    if v == 'F':
        return 'F' if neg_ok(P) else None
    if v == 'U':
        return 'U' if pos_ok(P) and neg_ok(C) else None
    return None


def verify(K, edges, claim, card):
    """Check a card's verdict and evidence against the image alone (works after a JSON round trip)."""
    rel = claim['rel']
    a, b = _landmarks(claim)
    if claim['kind'] == 'merge':
        Tw, Tn = wide_narrow(*claim['T'], rel)
        vals = []
        for tag, T in (('wide', Tw), ('narrow', Tn)):
            _, _, C, P = bounds(K, edges, T, rel)
            x = atom_ok('conn', card['atoms'].get(tag, {}), C, P, a, b)
            if x is None:
                return False
            vals.append(x)
        v = tv_and(vals[0], tv_not(vals[1]))
    else:
        _, _, C, P = bounds(K, edges, claim['T'], rel)
        x = atom_ok(ATOM_OF[claim['kind']], card['atoms'].get('main', {}), C, P, a, b, claim.get('s'))
        if x is None:
            return False
        v = tv_not(x) if claim['kind'] == 'closed' else x
    return VERDICT[v] == card.get('verdict')


# ------------------------------------------------------------------ witness fields for open questions
def field_from(K, edges, rel, member):
    """A field that renders exactly like K and has, at each threshold T in member, the region member[T] (a boolean grid
    between the certain and the possible cells). Raises if the constraints conflict."""
    e = np.concatenate([[-np.inf], np.asarray(edges, float), [np.inf]])
    k = np.maximum(K, 0)
    known = K >= 0
    L = np.where(known, e[k], np.nan)       # each value lies in (L, U]
    U = np.where(known, e[k + 1], np.nan)
    for T, S in member.items():
        into = S if rel == 'gt' else ~S     # gt: in S means > T; le: outside S means > T
        L = np.where(known & into, np.maximum(L, T), L)
        U = np.where(known & ~into, np.minimum(U, T), U)
    assert np.all(~known | (L < U)), 'conflicting membership'
    fin = np.isfinite(L) & np.isfinite(U)
    span = np.diff(np.asarray(edges, float)).min() if len(edges) > 1 else 1.0
    v = np.where(fin, (L + U) / 2, np.where(np.isfinite(U), U - span / 2, L + span / 2))  # strictly inside (L, U]
    return np.where(known, v, np.nan)


def witnesses(K, edges, claim):
    """(field answering yes, field answering no) for an open question; both render exactly like K."""
    rel = claim['rel']
    if claim['kind'] == 'merge':
        Tw, Tn = wide_narrow(*claim['T'], rel)
        _, _, Cw, Pw = bounds(K, edges, Tw, rel)
        _, _, Cn, Pn = bounds(K, edges, Tn, rel)
        a, b = tuple(claim['a']), tuple(claim['b'])
        f_yes = field_from(K, edges, rel, {Tw: Pw, Tn: Cn})  # joined as widely, separated as narrowly as possible
        if not atom('conn', Cw, a, b):
            f_no = field_from(K, edges, rel, {Tw: Cw, Tn: Cn})
        else:
            f_no = field_from(K, edges, rel, {Tw: Pw, Tn: Pn})
        return f_yes, f_no
    _, _, C, P = bounds(K, edges, claim['T'], rel)
    small, large = field_from(K, edges, rel, {claim['T']: C}), field_from(K, edges, rel, {claim['T']: P})
    return (small, large) if claim['kind'] == 'closed' else (large, small)


def split_legend(edges, thresholds):
    """Legend edges with the question's thresholds added (the class containing each threshold split at it)."""
    return sorted(set(map(float, edges)) | set(map(float, thresholds)))
