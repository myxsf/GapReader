# GapReader and GapCheck

Code and data for the paper

> **Locating Information Gaps and Dividing Human–AI Work in Understanding Scalar Field Visualizations Without Underlying Data**
> YuXiang Meng, Yu Dong, Lele Wang, Zhe Wang, Yang Gao, Tao Xu, Guihua Shan, and Jun Liu

Repository maintained by [myxsf](https://github.com/myxsf).

Analysts increasingly ask multimodal large language models (MLLMs) to read scalar field visualizations whose underlying
data they do not have. A colour-mapped image bins values into classes, so each cell may hold any value within its class.
When a question's threshold falls inside a class, two fields that render to the same image can give opposite answers:
the image has an _information gap_, and no reader, human or model, can close it.

- **GapReader** is a human–AI framework that divides the work of answering such questions. The MLLM only writes a
  structured query, the analyst confirms flagged thresholds, GapCheck decides, and the data provider discloses only the
  cells needed to settle an open question.
- **GapCheck** is the exact answerability checker that plugs into the assistant. It flags thresholds the model may have
  misread, decides whether the image settles the question, returns evidence the analyst can verify on the map, and
  requests only the missing cells from the data provider.

```
 analyst ──request──▶ 1 Query writing ──▶ 2 Threshold check ──▶ 3 Decision ──open──▶ 4 Data request ──▶ data provider
                        (MLLM)              (GapCheck flags,      (GapCheck:          (pull one path;
                                             analyst confirms)     yes / no /          push minimal evidence
                                                                   cannot tell)        only if still open)
 analyst ◀───────────────────────── answer with evidence verifiable on the map ◀──────────────────────────────┘
```

## Repository layout

| Path                                                   | Paper                       | Content                                                                                        |
| ------------------------------------------------------ | --------------------------- | ---------------------------------------------------------------------------------------------- |
| [`gapreader/framework.py`](gapreader/framework.py)     | Sec. IV, Fig. 2             | `GapReader`: the four stages                                                                   |
| [`gapreader/query.py`](gapreader/query.py)             | Sec. IV-A                   | Stage 1: query-writing prompt for the MLLM and parsing of its reply                            |
| [`gapreader/threshold.py`](gapreader/threshold.py)     | Sec. IV-A, Table I          | Stage 2: GapCheck's threshold flag                                                             |
| [`gapreader/gapcheck.py`](gapreader/gapcheck.py)       | Sec. IV-B, Fig. 3           | Stage 3: certain and possible cells, the decision rule, evidence, verification, witness fields |
| [`gapreader/datarequest.py`](gapreader/datarequest.py) | Sec. IV-C, Fig. 5, Table II | Stage 4: pull, push (minimal evidence) and GapReader's pull-then-push protocol                 |
| [`gapreader/image.py`](gapreader/image.py)             |                             | Decoding a published image into its class grid                                                 |
| [`gapreader/llm.py`](gapreader/llm.py)                 |                             | Client for OpenAI-compatible chat endpoints                                                    |
| [`examples/`](examples/)                               | Figs. 1–2                   | Two published images from the evaluation, with their refined images and recorded model replies |
| [`tests/`](tests/)                                     | Sec. IV-B                   | Exhaustive check of the decision rule on small maps; data-request and parsing tests            |
| [`user_study/`](user_study/)                           | Sec. V-E                    | Pilot user study: materials, anonymized responses, analysis and report                         |

## Installation

Python 3.9 or later.

```
pip install -e .
# or, to also install pytest for running the tests：
pip install -e ".[dev]"
```

## Quick start

GapCheck works on the class grid of a published image and the legend's class edges. A question is a dict:

| Kind        | Question                                                                   | Dict                                                             |
| ----------- | -------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| point       | is the marked cell beyond T?                                               | a connected question with `a == b`                               |
| connected   | do A and B lie in one edge-connected part of the region?                   | `dict(kind='conn', rel='gt', T=15, a=(r, c), b=(r, c))`          |
| closed      | does the part around A stay off the map border?                            | `dict(kind='closed', rel='gt', T=15, a=(r, c))`                  |
| area        | does the part around A have at least s cells?                              | `dict(kind='area', rel='gt', T=15, a=(r, c), s=100)`             |
| merge level | are A and B joined at the lower threshold but separated at the higher one? | `dict(kind='merge', rel='gt', T=(28, 28.5), a=(r, c), b=(r, c))` |

`rel='gt'` asks about the region above T, `rel='le'` about the region at or below T.

```python
import numpy as np
from gapreader import gapcheck

edges = [35, 60, 115, 150, 250]                    # legend class edges
K = np.array([[0, 0, 1, 1],                        # class of every cell (class k covers (edges[k-1], edges[k]])
              [1, 0, 0, 1],
              [1, 1, 0, 2]])
claim = dict(kind='conn', rel='gt', T=15, a=(0, 3), b=(2, 3))

card = gapcheck.evidence(K, edges, claim)          # {'verdict': 'Supported', 'atoms': {...}}
assert gapcheck.verify(K, edges, claim, card)      # the evidence checks out on the image alone
```

Here every cell is certainly above 15 except those of the lowest class, so a path of certain cells joins A and B. With
`T=40` the same question is open (`'NotEnoughInfo'`): 40 lies inside A's class (35, 60], so the evidence is a possible
path from A to B with no certain counterpart, and `gapcheck.witnesses` returns two fields that render to `K` and answer
yes and no.

## Examples

```
python examples/gapcheck_demo.py
python examples/gapreader_demo.py
python examples/gapreader_demo.py --item z500_0032 --style explicit
```

`gapreader_demo.py` replays the example of Fig. 2. The analyst asks whether A and B lie in one region where PM2.5
exceeds the WHO 2021 daily guideline. The recorded reply of Qwen3-VL-32B-Instruct reads the guideline as 35, a class
edge; GapCheck flags it, the analyst confirms 15, the image leaves the question open, and the data provider answers for
eight cells on one path, after which GapCheck decides yes and returns the path:

```
   1 query: conn gt T=35
   2 threshold 35 flagged (class edge not stated in the request)
     GapCheck asks the analyst which threshold is meant (query: T=35)
     analyst: 15
   2 analyst confirms T=15
   3 decision on the image: NotEnoughInfo
   4 pull: 8 cells in 1 round(s): Supported
Answer: Supported
```

In the second example the model writes a height in dagpm (588) against a legend in gpm; GapCheck flags it as far
outside the legend, and the confirmed question needs a pulled path and a pushed cut (26 cells in two rounds) to settle.
In both examples the data provider is simulated from the image with the threshold's class split at T, as in the paper's
replays.

### With a live MLLM

`--live` asks an MLLM instead of replaying the recorded reply. Any OpenAI-compatible endpoint works, for example a local
vLLM server. Put the settings in the environment or in a file `.env` in the working directory (it is ignored by git):

```
LLM_BASE_URL=http://127.0.0.1:8000
LLM_MODEL=Qwen/Qwen3-VL-32B-Instruct
LLM_API_KEY=...            # only if the endpoint needs a key
```

```
python examples/gapreader_demo.py --live --threshold ask
```

## Using GapReader in your own code

```python
from gapreader import FieldProvider, GapReader, image

layout = dict(edges=[...], colours=[...], origin=(x0, y0), s=cell_pixels, shape=(rows, cols))
K = image.load('map.png', layout)

reader = GapReader(confirm=lambda claim, reason: float(input(f'threshold ({reason})? ')),
                   provider=FieldProvider(field))      # or None: open questions are answered "cannot tell"
result = reader.answer(request_text, open('map.png', 'rb').read(), layout, K,
                       landmarks={'A': (r1, c1), 'B': (r2, c2)}, quantity='PM2.5', units='ug/m3')
print(result.verdict, result.card, result.exchange)
```

A data provider only needs to answer one-bit cell queries (`query(cells, T, rel)`) and, for pushing, to compute the
minimal evidence on its own field; `FieldProvider` does both from a field array.

## Tests

```
python -m pytest tests
```

`tests/test_gapcheck.py` enumerates every field consistent with small random maps and checks that GapCheck's decision
equals the exact answer for all question kinds and both relations, that every evidence card verifies, that altered
cards are rejected, and that the witness fields of open questions render like the map and answer yes and no.

## Data

The example images are from the evaluation set. The PM2.5 field is from Y. Dong, L. Wang, G. Shan and J. Liu, "An
integrated dataset of PM2.5, elevation, and meteorological variables over China at a 10-km resolution (2000–2023)",
Science Data Bank, doi:10.57760/sciencedb.35623, drawn with the PM2.5 24-hour classes of HJ 633. The 500 hPa
geopotential height is from the NCEP–DOE Reanalysis 2, drawn with 100 gpm classes.

## License

The code is released under the [MIT License](LICENSE).
