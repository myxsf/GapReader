# GapReader and GapCheck

Code, examples, and pilot user-study data for

> **Locating Information Gaps and Dividing Human–AI Work in Understanding Scalar Field Visualizations Without Underlying Data**<br>
> YuXiang Meng, Yu Dong, Lele Wang, Zhe Wang, Yang Gao, Tao Xu, Guihua Shan, Jun Liu<br>
> Under review. Repository maintained by [myxsf](https://github.com/myxsf).

<p align="center">
  <img src="docs/fig1.png" width="820" alt="An information gap on a PM2.5 map">
</p>

The map above bins PM2.5 into colour classes. The WHO guideline (15 µg/m³) falls inside the lowest class, so the image cannot tell whether A and B lie in one region above it: two different fields render to exactly this image, and one answers yes, the other no. We call this an *information gap*. A better model cannot close it; only whoever holds the data can.

GapCheck finds these gaps. Given the class grid of an image and the legend, it decides exactly whether the image answers a threshold question, returns evidence that can be checked on the map, and, if the question is open, works out which cells are missing. GapReader wraps GapCheck in a four-step workflow with an MLLM, the analyst, and the data provider (Fig. 2 of the paper):

<p align="center">
  <img src="docs/fig2.png" width="820" alt="GapReader workflow">
</p>

1. The MLLM turns the analyst's request into a structured query. This is the only step the model does.
2. GapCheck flags a threshold that looks misread (a class edge the request never mentions, or a value far outside the legend), and the analyst confirms the intended one.
3. GapCheck decides on the image: yes, no, or cannot tell.
4. If the question is open, GapCheck pulls the cells on one path from the data provider, and asks the provider to push minimal evidence only if that is not enough.

## Install

Python 3.9+.

```bash
pip install -e .
# or, to include pytest for running the tests:
pip install -e ".[dev]"
```

## A small example

A question is a dict. `rel='gt'` asks about the region above `T`, `rel='le'` about the region at or below `T`.

```python
import numpy as np
from gapreader import gapcheck

edges = [35, 60, 115, 150, 250]                    # legend; class k covers (edges[k-1], edges[k]]
K = np.array([[0, 0, 1, 1],                        # class of each cell
              [1, 0, 0, 1],
              [1, 1, 0, 2]])
claim = dict(kind="conn", rel="gt", T=15, a=(0, 3), b=(2, 3))

card = gapcheck.evidence(K, edges, claim)          # verdict 'Supported', with a path of certain cells
assert gapcheck.verify(K, edges, claim, card)      # checked against the image only
```

With `T=40` the same question becomes open (`'NotEnoughInfo'`), since 40 lies inside class `(35, 60]`. `gapcheck.witnesses(K, edges, claim)` then returns two fields that both render to `K` and give opposite answers.

| Kind | Question | Dict |
|---|---|---|
| point | is the cell above T? | `conn` with `a == b` |
| connected | are A and B in one edge-connected part of the region? | `dict(kind='conn', rel, T, a, b)` |
| closed | does the part around A stay off the map border? | `dict(kind='closed', rel, T, a)` |
| area | does the part around A have at least s cells? | `dict(kind='area', rel, T, a, s)` |
| merge level | are A and B joined at one threshold but not the other? | `dict(kind='merge', rel, T=(T1, T2), a, b)` |

## Examples from the paper

```bash
python examples/gapreader_demo.py                             # Fig. 2
python examples/gapreader_demo.py --item z500_0032 --style explicit
python examples/gapcheck_demo.py
```

`gapreader_demo.py` replays Fig. 2. Qwen3-VL-32B-Instruct reads "the WHO guideline" as 35, a class edge. GapCheck flags it, the analyst confirms 15, the image leaves the question open, and eight cells on one path settle it:

```text
   1 query: conn gt T=35
   2 threshold 35 flagged (class edge not stated in the request)
   2 analyst confirms T=15
   3 decision on the image: NotEnoughInfo
   4 pull: 8 cells in 1 round(s): Supported
Answer: Supported
```

In the second example the model writes a 500 hPa height in dagpm (588) against a legend in gpm; it is flagged as far outside the legend, and the confirmed question takes a pulled path plus a pushed cut (26 cells, two rounds).

Both demos replay recorded model replies, and the data provider is simulated from the image with the threshold's class split at `T`, as in the paper. To query a live model instead, set an OpenAI-compatible endpoint in the environment or in `.env`, then add `--live`:

```bash
LLM_BASE_URL=http://127.0.0.1:8000                 # e.g. a local vLLM server
LLM_MODEL=Qwen/Qwen3-VL-32B-Instruct
LLM_API_KEY=...                                    # if the endpoint needs one
# LLM_NO_TEMPERATURE=1 and LLM_MAX_TOKENS_FIELD=max_completion_tokens are needed by some reasoning models
```

## Using it on your own maps

```python
from gapreader import FieldProvider, GapReader, image

layout = dict(edges=[...], colours=[...], origin=(x0, y0), s=cell_pixels, shape=(rows, cols))
K = image.load("map.png", layout)

reader = GapReader(
    confirm=lambda claim, reason: float(input(f"threshold ({reason})? ")),
    provider=FieldProvider(field),                 # provider=None: open questions get "cannot tell"
)
result = reader.answer(
    request,
    open("map.png", "rb").read(),
    layout,
    K,
    landmarks={"A": (r1, c1), "B": (r2, c2)},
    quantity="PM2.5",
    units="ug/m3",
)
```

A data provider only has to answer one-bit queries, `query(cells, T, rel)`, and, for push, run GapCheck on its own field. `FieldProvider` does both from an array.

## Code and paper

| Paper | Code |
|---|---|
| Sec. IV-A, Table I | `gapreader/query.py`, `gapreader/threshold.py` |
| Sec. IV-B, decision rule, Fig. 3 | `gapreader/gapcheck.py` |
| Sec. IV-C, Fig. 5, Table II | `gapreader/datarequest.py` |
| Sec. IV, Fig. 2 | `gapreader/framework.py`, `examples/` |
| Sec. V-E, pilot study | `user_study/` (materials, responses, analysis) |

The full 61,648-question benchmark and model-replay scripts will be released upon acceptance.

`tests/test_gapcheck.py` enumerates every field consistent with small random maps and checks GapCheck's decision against the exact answer for all question kinds, both relations, and the evidence and witness fields.

```bash
python -m pytest tests
```

## Data

The example maps come from the evaluation set. PM2.5: Dong et al., Science Data Bank, [doi:10.57760/sciencedb.35623](https://doi.org/10.57760/sciencedb.35623), with the 24-hour classes of HJ 633. 500 hPa height: NCEP–DOE Reanalysis 2, 100 gpm classes.

## Citation

```bibtex
@misc{meng2026gapreader,
  title  = {Locating Information Gaps and Dividing Human--{AI} Work in Understanding Scalar Field Visualizations Without Underlying Data},
  author = {Meng, YuXiang and Dong, Yu and Wang, Lele and Wang, Zhe and Gao, Yang and Xu, Tao and Shan, Guihua and Liu, Jun},
  year   = {2026},
  note   = {Under review},
  url    = {https://github.com/myxsf/GapReader}
}
```

## License

MIT, see [LICENSE](LICENSE).
