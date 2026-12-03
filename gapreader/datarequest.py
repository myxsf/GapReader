"""GapCheck missing-data request (paper, Sec. IV-C).

Only the data holder can settle an open question. The data provider discloses one bit per queried cell and threshold:
whether the cell's value lies beyond the threshold. Two ways of obtaining the bits:

    pull   the analyst's side requests the unknown cells on the possible path with the fewest of them and decides
           again, one path per round (area questions: the unknown cells bordering the known part of A's region)
    push   the data provider runs GapCheck on its own field and returns, in one round, the minimal evidence: the fewest
           uncertain cells that settle the answer (a path of cells beyond T, found with Dijkstra, or a separating cut,
           found as a minimum vertex cut; for area questions a greedy set or the fence around A's region)

settle() is the GapReader protocol: pull one path first, and ask the data provider to push only if the question
remains open. If every reply is truthful, each exchange ends with the answer of the actual field.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra, maximum_flow

from . import gapcheck as G

N4 = G.N4
EPS = 1e-7      # cost of entering a cell already known to be in the region (csgraph drops explicit zeros)
BIG = 1 << 20   # "infinite" capacity in the cut network (larger than any number of cells)


# ------------------------------------------------------------------ the data provider
class FieldProvider:
    """A data provider that holds the field F. It answers one-bit cell queries and computes minimal evidence on its
    own field; nothing else leaves it. `disclosed` counts the bits it has released."""

    def __init__(self, F):
        self.F = np.asarray(F, float)
        self.disclosed = 0

    @classmethod
    def from_classes(cls, K, edges):
        """A provider whose field is known only up to a finer legend (e.g. the image with the class split at T):
        every cell takes the midpoint of its class; the outer classes extend by half the width of their neighbour."""
        e = np.asarray(edges, float)
        mids = np.concatenate([[e[0] - (e[1] - e[0]) / 2], (e[:-1] + e[1:]) / 2, [e[-1] + (e[-1] - e[-2]) / 2]])
        return cls(np.where(K >= 0, mids[np.maximum(K, 0)], np.nan))

    def region(self, T, rel):
        """The provider's own region at T (used only inside the provider)."""
        return G.sat(self.F, T, rel)

    def query(self, cells, T, rel):
        """One bit per cell: is the value beyond T?"""
        S = self.region(T, rel)
        self.disclosed += len(cells)
        return [bool(S[q]) for q in cells]


@dataclass
class Exchange:
    """Outcome of a data request for one question."""
    verdict: str                      # 'Supported' or 'Refuted' once settled
    cells: list = field(default_factory=list)   # (T, cell, bit) disclosed by the provider
    rounds: int = 0
    searched: bool = False            # the provider searched for minimal evidence
    route: str = ''                   # 'pull', 'push' or 'pull+push'
    evidence: dict = None             # GapCheck's evidence on the refined knowledge (connected and closed questions)

    @property
    def n_cells(self):
        return len(self.cells)


# ------------------------------------------------------------------ graph search
def _pairs(idx, dr, dc):
    H, W = idx.shape
    r0, r1, c0, c1 = max(0, -dr), H - max(0, dr), max(0, -dc), W - max(0, dc)
    U = idx[r0:r1, c0:c1]
    V = idx[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    m = (U >= 0) & (V >= 0)
    return U[m], V[m]


def best_path(S, cost, a, goal):
    """Minimum-cost path inside S from a to any goal cell; cost[v] is paid on entering v. None if unreachable."""
    if not S[a]:
        return None
    idx = -np.ones(S.shape, np.int64)
    n = int(S.sum())
    idx[S] = np.arange(n)
    cv = cost[S]
    U, V = zip(*[_pairs(idx, dr, dc) for dr, dc in N4])
    U = np.concatenate(U)
    V = np.concatenate(V)
    A = csr_matrix((cv[V], (U, V)), shape=(n, n))
    dist, pred = dijkstra(A, directed=True, indices=int(idx[a]), return_predecessors=True)
    gi = idx[goal & S]
    gi = gi[np.isfinite(dist[gi])]
    if len(gi) == 0:
        return None
    t = int(gi[np.argmin(dist[gi])])
    cells = np.argwhere(S)
    out = [t]
    while out[-1] != idx[a]:
        out.append(int(pred[out[-1]]))
    return [tuple(map(int, cells[i])) for i in out[::-1]]


def goal_of(kind, shape, b):
    """Goal cells of a path: b (conn) or the map border (open)."""
    g = np.zeros(shape, bool)
    if kind == 'conn':
        g[b] = True
    else:
        g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = True
    return g


def _cut_network(P, cuttable, a, kind, b):
    """Node-split flow network inside P: in-node 2i, out-node 2i+1, capacity 1 for cuttable cells."""
    n = int(P.sum())
    idx = -np.ones(P.shape, np.int64)
    idx[P] = np.arange(n)
    cap = np.where(cuttable[P], 1, BIG)
    rows, cols, data = [2 * np.arange(n)], [2 * np.arange(n) + 1], [cap]
    for dr, dc in N4:
        U, V = _pairs(idx, dr, dc)
        rows.append(2 * U + 1)
        cols.append(2 * V)
        data.append(np.full(len(U), BIG))
    N = 2 * n + 1
    if kind == 'conn':
        sink = 2 * int(idx[b]) + 1
    else:
        e = idx[goal_of('open', P.shape, None) & P]
        rows.append(2 * e + 1)
        cols.append(np.full(len(e), 2 * n))
        data.append(np.full(len(e), BIG))
        sink = 2 * n
    A = csr_matrix((np.concatenate(data).astype(np.int32), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    A.sum_duplicates()
    return A, 2 * int(idx[a]), sink, idx


def min_cut(P, cuttable, a, kind, b):
    """Fewest cuttable cells whose removal from P separates a from b (conn) or from the map border (open)."""
    A, source, sink, _ = _cut_network(P, cuttable, a, kind, b)
    return int(maximum_flow(A, source, sink, method='dinic').flow_value)


def min_cut_cells(P, cuttable, a, kind, b):
    """The cells of a minimum cut (see min_cut): saturated cell edges between the source side and the sink side."""
    A, source, sink, idx = _cut_network(P, cuttable, a, kind, b)
    res = maximum_flow(A, source, sink, method='dinic')
    R = (A - res.flow).tocsr()
    R.data[R.data < 0] = 0
    R.eliminate_zeros()
    reach = np.zeros(A.shape[0], bool)
    reach[breadth_first_order(R, source, directed=True, return_predecessors=False)] = True
    cells = np.argwhere(P)
    cut = [tuple(map(int, cells[i])) for i in range(len(cells)) if reach[2 * i] and not reach[2 * i + 1]]
    assert len(cut) == res.flow_value, 'cut does not match the flow value'
    return cut


# ------------------------------------------------------------------ connected and closed questions
def _setup(K, edges, claim):
    if claim['kind'] not in ('conn', 'closed'):
        raise ValueError('pull/push for connected and closed questions; use area_* or merge_* for the others')
    kind = 'conn' if claim['kind'] == 'conn' else 'open'
    a, b = G._landmarks(claim)
    _, _, C, P = G.bounds(K, edges, claim['T'], claim['rel'])
    return kind, a, b, C, P


def _answer(claim, atom_value):
    """Verdict of the question from the value of its atom (closed questions negate 'open')."""
    v = 'T' if atom_value else 'F'
    return G.VERDICT[G.tv_not(v) if claim['kind'] == 'closed' else v]


def _status(kind, Ck, Pk, a, b):
    return G.tv_atom(kind, Ck, Pk, a=a, b=b)


def pull_path(kind, Ck, Pk, a, b):
    """The unknown cells on the possible path with the fewest of them."""
    U = Pk & ~Ck
    path = best_path(Pk, np.where(U, 1.0, EPS), a, goal_of(kind, Ck.shape, b))
    return [q for q in path if U[q]]


def _disclose(ex, provider, cells, T, rel, Ck, Pk):
    for q, bit in zip(cells, provider.query(cells, T, rel)):
        Ck[q] = Pk[q] = bit
        ex.cells.append((T, q, bit))


def minimal_evidence(kind, C, P, M, a, b):
    """Computed by the data provider on its own region M: ('path' or 'cut', uncertain cells to disclose)."""
    U = P & ~C
    if G.atom(kind, M | C, a, b):
        path = best_path(M | C, np.where(U, 1.0, EPS), a, goal_of(kind, C.shape, b))
        return 'path', [q for q in path if U[q]]
    return 'cut', min_cut_cells(P, U & ~M, a, kind, b)


def _finish(ex, claim, kind, Ck, Pk, a, b):
    v = _status(kind, Ck, Pk, a, b)
    assert v != 'U', 'question still open'
    ex.verdict = _answer(claim, v == 'T')
    ex.evidence = dict(value=v, **G.atom_evidence(kind, Ck, Pk, v, a, b))
    return ex


def pull(K, edges, claim, provider, max_rounds=None):
    """Pull one path per round until GapCheck decides (or max_rounds is reached: verdict 'NotEnoughInfo')."""
    kind, a, b, C, P = _setup(K, edges, claim)
    Ck, Pk = C.copy(), P.copy()
    ex = Exchange(verdict='NotEnoughInfo', route='pull')
    while _status(kind, Ck, Pk, a, b) == 'U':
        if max_rounds is not None and ex.rounds >= max_rounds:
            return ex
        _disclose(ex, provider, pull_path(kind, Ck, Pk, a, b), claim['T'], claim['rel'], Ck, Pk)
        ex.rounds += 1
    return _finish(ex, claim, kind, Ck, Pk, a, b)


def _push_into(ex, provider, claim, kind, Ck, Pk, a, b):
    M = provider.region(claim['T'], claim['rel']) & Pk
    _, cells = minimal_evidence(kind, Ck, Pk, M, a, b)
    _disclose(ex, provider, cells, claim['T'], claim['rel'], Ck, Pk)
    ex.rounds += 1
    ex.searched = True


def push(K, edges, claim, provider):
    """The data provider computes and returns the minimal evidence in one round."""
    kind, a, b, C, P = _setup(K, edges, claim)
    Ck, Pk = C.copy(), P.copy()
    ex = Exchange(verdict='NotEnoughInfo', route='push')
    if _status(kind, Ck, Pk, a, b) == 'U':
        _push_into(ex, provider, claim, kind, Ck, Pk, a, b)
    return _finish(ex, claim, kind, Ck, Pk, a, b)


def settle(K, edges, claim, provider):
    """GapReader's data request: pull one path; if the question is still open, the provider pushes the minimal
    evidence for the remaining unknown cells. At most two rounds; the provider searches only in the second."""
    kind, a, b, C, P = _setup(K, edges, claim)
    Ck, Pk = C.copy(), P.copy()
    ex = Exchange(verdict='NotEnoughInfo', route='pull')
    if _status(kind, Ck, Pk, a, b) == 'U':
        _disclose(ex, provider, pull_path(kind, Ck, Pk, a, b), claim['T'], claim['rel'], Ck, Pk)
        ex.rounds += 1
        if _status(kind, Ck, Pk, a, b) == 'U':
            _push_into(ex, provider, claim, kind, Ck, Pk, a, b)
            ex.route = 'pull+push'
    return _finish(ex, claim, kind, Ck, Pk, a, b)


def release_classes(K, edges, claim):
    """Cells disclosed if the provider released the uncertain classes instead (every possible but not certain cell)."""
    _, _, C, P = G.bounds(K, edges, claim['T'], claim['rel'])
    return int((P & ~C).sum())


# ------------------------------------------------------------------ area questions
def area_pull(K, edges, claim, provider):
    """Ring by ring: each round asks every unknown cell bordering the known part of A's region (A itself first).
    Returns (verdict, cells disclosed, rounds)."""
    T, rel, a, s = claim['T'], claim['rel'], tuple(claim['a']), claim['s']
    _, _, C, P = G.bounds(K, edges, T, rel)
    M = provider.region(T, rel) & P
    Ck, Pk = C.copy(), P.copy()
    bits = rounds = 0
    while True:
        if G.atom('area', Ck, a, s=s):
            return 'Supported', bits, rounds
        if not G.atom('area', Pk, a, s=s):
            return 'Refuted', bits, rounds
        U = Pk & ~Ck
        if not Ck[a]:
            ask = np.zeros_like(U)
            ask[a] = True
        else:
            ask = ndi.binary_dilation(G.component(Ck, a), G.S4) & U
        Ck[ask] = M[ask]
        Pk[ask] = M[ask]
        bits += int(ask.sum())
        rounds += 1


def area_push(K, edges, claim, provider):
    """Evidence computed by the provider, one round. Yes: the s cells of the region nearest to A, counting uncertain
    cells as cost 1 (greedy, an upper bound on the minimum). No: the fence, the uncertain cells that border A's actual
    region from outside. Returns (verdict, cells disclosed)."""
    T, rel, a, s = claim['T'], claim['rel'], tuple(claim['a']), claim['s']
    _, _, C, P = G.bounds(K, edges, T, rel)
    M = provider.region(T, rel) & P
    U = P & ~C
    if G.atom('area', M | C, a, s=s):
        S = M | C
        idx = -np.ones(S.shape, np.int64)
        n = int(S.sum())
        idx[S] = np.arange(n)
        cv = np.where(U[S], 1.0, EPS)
        Us, Vs = zip(*[_pairs(idx, dr, dc) for dr, dc in N4])
        Us = np.concatenate(Us)
        Vs = np.concatenate(Vs)
        A = csr_matrix((cv[Vs], (Us, Vs)), shape=(n, n))
        dist = dijkstra(A, directed=True, indices=int(idx[a]))
        order = np.argsort(dist, kind='stable')[:s]
        cells = np.argwhere(S)[order]
        return 'Supported', int(U[a]) + int(sum(U[tuple(c)] for c in cells if tuple(c) != a))
    R = G.component(M | C, a)
    if not R.any():
        return 'Refuted', 1  # A itself is uncertain and lies outside the region
    return 'Refuted', int((ndi.binary_dilation(R, G.S4) & ~R & U).sum())


# ------------------------------------------------------------------ merge-level questions
def _merge_atoms(K, edges, claim, provider):
    rel, a, b = claim['rel'], tuple(claim['a']), tuple(claim['b'])
    Tw, Tn = G.wide_narrow(*claim['T'], rel)
    atoms = {}
    for key, T in (('w', Tw), ('n', Tn)):
        _, _, C, P = G.bounds(K, edges, T, rel)
        M = provider.region(T, rel) & P
        atoms[key] = dict(T=T, C=C, P=P, M=M, U=P & ~C, tv=G.tv_atom('conn', C, P, a=a, b=b),
                          true=G.atom('conn', M | C, a, b))
    return atoms, a, b


def merge_push(K, edges, claim, provider):
    """Minimal evidence, one round. Yes: a path at the wider threshold and a cut at the narrower one (each only where
    the image leaves that part open). No: a cut at the wider or a path at the narrower threshold, whichever is
    cheaper. Returns (verdict, cells disclosed)."""
    atoms, a, b = _merge_atoms(K, edges, claim, provider)

    def cost(key, want_true):
        x = atoms[key]
        if x['tv'] != 'U':
            return 0
        if want_true:
            path = best_path(x['M'] | x['C'], np.where(x['U'], 1.0, EPS), a, goal_of('conn', x['C'].shape, b))
            return int(sum(x['U'][q] for q in path))
        return int(min_cut(x['P'], x['U'] & ~x['M'], a, 'conn', b))

    if atoms['w']['true'] and not atoms['n']['true']:
        return 'Supported', cost('w', True) + cost('n', False)
    cand = []
    if not atoms['w']['true'] and atoms['w']['tv'] == 'U':
        cand.append(cost('w', False))
    if atoms['n']['true'] and atoms['n']['tv'] == 'U':
        cand.append(cost('n', True))
    return 'Refuted', min(cand)


def merge_pull(K, edges, claim, provider):
    """Pull paths at the wider threshold until decided, then, if still needed, at the narrower one.
    Returns (verdict, cells disclosed, rounds)."""
    atoms, a, b = _merge_atoms(K, edges, claim, provider)
    bits = rounds = 0
    for key in ('w', 'n'):
        x = atoms[key]
        if x['tv'] == 'U':
            Ck, Pk = x['C'].copy(), x['P'].copy()
            while _status('conn', Ck, Pk, a, b) == 'U':
                ask = pull_path('conn', Ck, Pk, a, b)
                for q in ask:
                    Ck[q] = Pk[q] = x['M'][q]
                bits += len(ask)
                rounds += 1
            v = _status('conn', Ck, Pk, a, b) == 'T'
        else:
            v = x['tv'] == 'T'
        if key == 'w' and not v:
            return 'Refuted', bits, rounds
        if key == 'n':
            return ('Refuted' if v else 'Supported'), bits, rounds
