"""GapCheck on two published images from the evaluation.

For each example: decode the published image, decide the question, check the evidence card, build two fields that
render to the same image but answer differently, and compare the ways of obtaining the missing cells from a data
provider. The provider's field is simulated from the image with the threshold's class split at T (as in Table II).

usage: python examples/gapcheck_demo.py
"""

import json

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from gapreader import datarequest as DR, gapcheck as G, image as IM

DATA = ROOT / "examples" / "data"

for name in ("pm25_0000", "z500_0032"):
    item, layout, K = IM.load_item(DATA / f"{name}.json", "coarse")
    edges = layout["edges"]
    claim = dict(kind="conn", rel=item["rel"], T=float(item["T"]), a=tuple(item["a"]), b=tuple(item["b"]))
    C, P = G.certain_possible(K, edges, claim["T"], claim["rel"])
    print(f"\n== {name}: are A{claim['a']} and B{claim['b']} joined where the value is above {claim['T']:g}?")
    print(f"   grid {K.shape}, legend edges {edges}")
    print(f"   certain cells {int(C.sum())}, possible cells {int(P.sum())}, uncertain {int((P & ~C).sum())}")

    card = G.evidence(K, edges, claim)
    ok = G.verify(K, edges, claim, json.loads(json.dumps(card)))
    print(f"   GapCheck verdict: {card['verdict']}  (evidence verifies on the image: {ok})")
    main = card["atoms"]["main"]
    if main.get("pos"):
        print(f"   possible path A to B: {len(main['pos']['path'])} cells")
    if main.get("closed") is not None:
        print(f"   certain part around A: {len(main['closed'])} cells, does not reach B")

    if card["verdict"] == "NotEnoughInfo":
        f_yes, f_no = G.witnesses(K, edges, claim)
        same = (G.classify(f_yes, edges) == K).all() and (G.classify(f_no, edges) == K).all()
        print(
            f"   two fields render to this image: {same}; they answer {G.truth(f_yes, claim)} and {G.truth(f_no, claim)}"
        )

        _, rlayout, Kr = IM.load_item(DATA / f"{name}.json", "refined")
        provider = DR.FieldProvider.from_classes(Kr, rlayout["edges"])
        print(f"   data request (actual answer: {'yes' if item['truth'] else 'no'}):")
        print(f"     release the uncertain classes   {DR.release_classes(K, edges, claim):6d} cells, 1 round")
        for label, fn in (
            ("pull", DR.pull),
            ("push (minimal evidence)", DR.push),
            ("pull one path, then push", DR.settle),
        ):
            ex = fn(K, edges, claim, provider)
            print(
                f"     {label:31s} {ex.n_cells:6d} cells, {ex.rounds} round(s), provider searched: {ex.searched}, "
                f"answer {ex.verdict}"
            )
