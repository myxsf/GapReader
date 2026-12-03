"""Query parsing (stage 1) and the threshold check (stage 2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gapreader import query, threshold  # noqa: E402

PM25 = [35.0, 60.0, 115.0, 150.0, 250.0]
Z500 = [5400.0, 5500.0, 5600.0, 5700.0, 5800.0, 5900.0]


def test_parse():
    assert query.parse('{"claim": "connected", "T": 15, "rel": "above"}') == dict(claim='connected', T=15.0, rel='above')
    assert query.parse("Thinking... {'claim': 'closed', 'T': 5880, 'rel': 'above'}")['claim'] == 'closed'
    assert query.parse('<|begin_of_box|>{"claim": "connected", "T": "35", "rel": "above"}<|end_of_box|>')['T'] == 35.0
    assert query.parse('no json here') is None
    assert query.parse('{"claim": "connected", "T": "the WHO value", "rel": "above"}')['T'] is None


def test_to_claim():
    marks = {'A': (1, 2), 'B': (3, 4)}
    c = query.to_claim(dict(claim='connected', T=15.0, rel='above'), marks)
    assert c == dict(kind='conn', rel='gt', T=15.0, a=(1, 2), b=(3, 4))
    assert query.to_claim(dict(claim='connected', T=15.0, rel='above'), {'A': (1, 2)}) is None
    assert query.to_claim(dict(claim='area', T=15.0, rel='above'), marks) is None


def test_flag_named_threshold_replaced_by_class_edge():
    request = 'Do A and B lie in one connected region where PM2.5 exceeds the WHO 2021 daily air quality guideline?'
    assert threshold.flag_threshold(35, PM25, request)
    assert not threshold.flag_threshold(15, PM25, request)


def test_stated_edge_is_not_flagged():
    assert not threshold.flag_threshold(35, PM25, 'Is PM2.5 above 35 micrograms per cubic metre between A and B?')
    assert not threshold.flag_threshold(5800, Z500, 'Is the height above 580 dagpm?')  # 10 x a stated number


def test_unit_slip():
    assert threshold.flag_reason(588, Z500, 'Is the height above 588 dagpm?') == 'far outside the legend'
    assert not threshold.flag_threshold(5880, Z500, 'Is the height above 588 dagpm?')
