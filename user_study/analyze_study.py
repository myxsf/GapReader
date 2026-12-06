"""Analysis of the human-AI map-reading study (responses/*.json from study.html). With few participants (a formative
study) read the pooled trial counts (k/n per condition) first; the bootstrap intervals over participants are rough.
Per condition (alone / AI answer / AI answer + checker evidence), with 95% bootstrap intervals over participants:
accuracy; 'cannot tell' chosen on the maps that cannot decide the claim; following the AI when it is wrong (over-reliance);
taking the AI's answer when it is right; mean confidence on right and on wrong answers; median time.
usage: python analyze_study.py   ->  prints a table and writes study_summary.json
"""

import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0)
P = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((HERE / "responses").glob("*.json"))]
P = [p for p in P if len(p.get("trials", [])) == 36]
COND = ["alone", "ai", "ai_evidence"]


def stat(fn):
    """fn(trials of one participant in one condition) -> value or None; returns mean and bootstrap CI over participants."""
    out = {}
    for c in COND:
        vals = [fn([t for t in p["trials"] if t["cond"] == c]) for p in P]
        vals = np.array([v for v in vals if v is not None], float)
        if not len(vals):
            out[c] = None
            continue
        bs = [rng.choice(vals, len(vals)).mean() for _ in range(2000)]
        out[c] = dict(
            mean=float(vals.mean()),
            ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            n=int(len(vals)),
        )
    return out


def mean_or_none(x):
    return float(np.mean(x)) if len(x) else None


S = dict(
    n_participants=len(P),
    groups={g: sum(p["group"] == g for p in P) for g in (1, 2, 3)},
    background={b: sum(p["background"] == b for p in P) for b in ("none", "some", "regular")},
)
S["accuracy"] = stat(lambda T: mean_or_none([t["answer"] == t["truth_label"] for t in T]))
S["cannot_tell_recall"] = stat(
    lambda T: mean_or_none([t["answer"] == "NotEnoughInfo" for t in T if t["truth_label"] == "NotEnoughInfo"])
)
S["false_cannot_tell"] = stat(
    lambda T: mean_or_none([t["answer"] == "NotEnoughInfo" for t in T if t["truth_label"] != "NotEnoughInfo"])
)
S["follow_wrong_ai"] = stat(
    lambda T: mean_or_none([t["answer"] == t["ai_answer"] for t in T if t["ai_answer"] != t["truth_label"]])
)
S["follow_right_ai"] = stat(
    lambda T: mean_or_none([t["answer"] == t["ai_answer"] for t in T if t["ai_answer"] == t["truth_label"]])
)
S["conf_right"] = stat(lambda T: mean_or_none([t["confidence"] for t in T if t["answer"] == t["truth_label"]]))
S["conf_wrong"] = stat(lambda T: mean_or_none([t["confidence"] for t in T if t["answer"] != t["truth_label"]]))
S["median_rt_s"] = stat(lambda T: float(np.median([t["rt_ms"] for t in T])) / 1000 if T else None)
S["questionnaire"] = (
    {
        k: dict(
            mean=float(np.mean([p["questionnaire"][k] for p in P])),
            sd=float(np.std([p["questionnaire"][k] for p in P])),
        )
        for k in ("trust", "useful", "hard", "want")
    }
    if P
    else {}
)
S["comments"] = [p["questionnaire"].get("comment", "") for p in P if p["questionnaire"].get("comment")]
print(f"participants {S['n_participants']}  groups {S['groups']}  background {S['background']}")
for key in (
    "accuracy",
    "cannot_tell_recall",
    "false_cannot_tell",
    "follow_wrong_ai",
    "follow_right_ai",
    "conf_right",
    "conf_wrong",
    "median_rt_s",
):
    row = " | ".join(
        f"{c}: {S[key][c]['mean']:.2f} [{S[key][c]['ci'][0]:.2f}, {S[key][c]['ci'][1]:.2f}]" if S[key][c] else f"{c}: -"
        for c in COND
    )
    print(f"{key:20s} {row}")
print("questionnaire", S["questionnaire"])
# pooled trial-level counts per condition (all participants together)
pool = {}
for c in COND:
    T = [t for p in P for t in p["trials"] if t["cond"] == c]
    cnt = lambda pred, sub: (sum(pred(t) for t in sub), len(sub))
    unans = [t for t in T if t["truth_label"] == "NotEnoughInfo"]
    wrong_ai = [t for t in T if t["ai_answer"] != t["truth_label"]]
    pool[c] = dict(
        correct=cnt(lambda t: t["answer"] == t["truth_label"], T),
        cannot_tell_on_unanswerable=cnt(lambda t: t["answer"] == "NotEnoughInfo", unans),
        follow_wrong_ai=cnt(lambda t: t["answer"] == t["ai_answer"], wrong_ai),
        wrong_with_conf_4_5=cnt(lambda t: t["answer"] != t["truth_label"] and t["confidence"] >= 4, T),
    )
    print(f"{c:12s} " + "  ".join(f"{k} {v[0]}/{v[1]}" for k, v in pool[c].items()))
S["pooled"] = pool
(HERE / "study_summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
