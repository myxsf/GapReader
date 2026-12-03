"""GapReader: dividing the work of understanding a scalar field visualization (paper, Sec. IV and Fig. 2).

    1 Query writing     the MLLM translates the analyst's request into a structured query
    2 Threshold check   GapCheck flags a threshold the model may have misread; the analyst confirms which one is meant
    3 Decision          GapCheck decides on the image whether the question is settled, with verifiable evidence
    4 Data request      if the question is open: pull one path from the data provider, push only if still open

Each party sees only what its step requires: the MLLM sees the image and the request, GapCheck sees the image, the
legend and the query, and the data provider sees only requests for individual cells (or the query, when it pushes).
Without a data provider, an open question is answered "cannot tell" (NotEnoughInfo).
"""
from dataclasses import dataclass, field

from . import datarequest, gapcheck, query, threshold


@dataclass
class Result:
    verdict: str                          # 'Supported', 'Refuted' or 'NotEnoughInfo'
    claim: dict = None                    # the query GapCheck decided
    reply: str = None                     # the MLLM's raw reply
    flag: str = None                      # why the threshold was flagged, if it was
    confirmed_T: float = None             # the threshold the analyst confirmed
    card: dict = None                     # GapCheck's verdict and evidence on the published image
    exchange: datarequest.Exchange = None  # the data request, if the image left the question open
    log: list = field(default_factory=list)


class GapReader:
    """write: callable(png_bytes, request, quantity, units, markers) -> (reply, call); defaults to query.write_query.
    confirm: callable(claim, reason) -> threshold the analyst means; called only for flagged thresholds.
    provider: a data provider (e.g. datarequest.FieldProvider) or None.
    on_log: optional callable receiving each step's log line as it happens."""

    def __init__(self, write=None, confirm=None, provider=None, on_log=None):
        self.write = write or query.write_query
        self.confirm = confirm
        self.provider = provider
        self.on_log = on_log

    def _log(self, res, line):
        res.log.append(line)
        if self.on_log is not None:
            self.on_log(line)

    def answer(self, request, png_bytes, layout, K, landmarks, quantity, units=''):
        edges = layout['edges']
        markers = 'A and B' if 'B' in landmarks else 'A'
        res = Result(verdict='NotEnoughInfo')

        # 1 query writing
        res.reply, call = self.write(png_bytes, request, quantity, units, markers)
        claim = query.to_claim(call, landmarks)
        if claim is None:
            self._log(res, '1 query could not be parsed: passed to the analyst')
            return res
        self._log(res, f"1 query: {claim['kind']} {claim['rel']} T={claim['T']:g}")

        # 2 threshold check
        res.flag = threshold.flag_reason(claim['T'], edges, request)
        if res.flag:
            self._log(res, f"2 threshold {claim['T']:g} flagged ({res.flag})")
            if self.confirm is not None:
                claim['T'] = res.confirmed_T = float(self.confirm(dict(claim), res.flag))
                self._log(res, f"2 analyst confirms T={claim['T']:g}")
        else:
            self._log(res, '2 threshold not flagged')
        res.claim = claim

        # 3 decision
        res.card = gapcheck.evidence(K, edges, claim)
        res.verdict = res.card['verdict']
        self._log(res, f'3 decision on the image: {res.verdict}')
        if res.verdict != 'NotEnoughInfo':
            return res

        # 4 data request
        if self.provider is None:
            self._log(res, '4 open question and no data provider: cannot tell')
            return res
        res.exchange = datarequest.settle(K, edges, claim, self.provider)
        res.verdict = res.exchange.verdict
        self._log(res, f'4 {res.exchange.route}: {res.exchange.n_cells} cells in {res.exchange.rounds} round(s): {res.verdict}')
        return res
