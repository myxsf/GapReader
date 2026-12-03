"""GapReader end to end on the example of Fig. 2 of the paper.

The analyst asks whether A and B lie in one region where PM2.5 exceeds the WHO 2021 daily guideline. By default the
MLLM's reply is the one recorded in the evaluation (Qwen3-VL-32B-Instruct), which reads the guideline as 35, a class
edge; GapCheck flags it, the analyst confirms 15, the image leaves the question open, and one pulled path settles it.

usage: python examples/gapreader_demo.py [--item pm25_0000|z500_0032] [--style named|explicit] [--threshold T] [--live]
  --threshold T   the threshold the analyst confirms when asked (default: the intended one; 'ask' to type it in)
  --live          ask a live MLLM instead of replaying the recorded reply (endpoint and model from .env, see README)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gapreader import FieldProvider, GapReader, image as IM, query  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--item', default='pm25_0000')
ap.add_argument('--style', default='named', choices=['named', 'explicit'])
ap.add_argument('--threshold', default=None)
ap.add_argument('--live', action='store_true')
args = ap.parse_args()

DATA = ROOT / 'examples' / 'data'
item, layout, K = IM.load_item(DATA / f'{args.item}.json', 'coarse')
_, rlayout, Kr = IM.load_item(DATA / f'{args.item}.json', 'refined')
req = next(r for r in item['requests'] if r['style'] == args.style)
png = (DATA / layout['image']).read_bytes()
landmarks = {'A': tuple(item['a']), 'B': tuple(item['b'])}


def recorded(png_bytes, request, quantity, units, markers):
    reply = req['recorded_reply']['reply']
    return reply, query.parse(reply)


def confirm(claim, reason):
    print(f"     GapCheck asks the analyst which threshold is meant (query: T={claim['T']:g})")
    if args.threshold == 'ask':
        return float(input('     threshold: '))
    T = float(args.threshold) if args.threshold is not None else float(req['intended']['T'])
    print(f'     analyst: {T:g}')
    return T


reader = GapReader(write=None if args.live else recorded, confirm=confirm,
                   provider=FieldProvider.from_classes(Kr, rlayout['edges']), on_log=lambda line: print('  ', line))
print(f"Request: {req['text']}")
res = reader.answer(req['text'], png, layout, K, landmarks, req['quantity'], req['units'])
print(f'Answer: {res.verdict}')
if res.exchange is not None and res.exchange.evidence and res.exchange.evidence.get('pos'):
    path = res.exchange.evidence['pos']['path']
    print(f'Evidence: a path of {len(path)} cells from A to B, every cell known to be above the threshold')
