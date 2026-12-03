# Pilot user study

Data, materials and analysis of the six-participant pilot study in Section V-E of the paper. The study examines whether
people adopt answers that GapCheck has checked.

## Participants

Six participants, experts and volunteers recruited through experts who collaborate with our institute on this project,
none of them authors: aged 23–44 (median 35), 1.5–21 years of expertise (median 8.5), normal colour vision. They took
part without payment, anonymously and with informed consent. Two participants were assigned to each of the three groups.

One further response was excluded before analysis because the organizer was told that the participant had answered in
error; that participant's median time per question was 4.9 s. The file is kept in [`excluded/`](excluded/) for
completeness and is not read by the analysis.

## Design

- **Questions.** 36 connected questions ("Do A and B lie in one connected region where the value is above T?") on
  published images from six domains: PM2.5, precipitation, sea-surface temperature, elevation, 500 hPa geopotential
  height and outgoing longwave radiation. The correct answer is "yes", "no" and "cannot tell" for twelve questions each,
  so one image in three is open.
- **Model answers.** The answers shown are the recorded answers of Qwen3-VL-32B-Instruct, read from the image alone. In
  each answer category the model is right on six questions and wrong on six.
- **Blocks.** Three blocks of twelve questions, always in this order:
  1. the image alone;
  2. the image with the model's answer;
  3. the model's answer together with GapCheck's verdict and evidence drawn on the map (hatched: cells whose class
     contains the threshold; blue: a connecting path; red: a closed region around A).
- **Balancing.** The 36 images form three sets of twelve, each with two right and two wrong model answers per answer
  category. The sets rotate over the three blocks across the groups, so every image appears equally often in every
  block. The order of questions within a block is randomized per participant.
- **Measures.** Answer (yes / no / cannot tell), confidence (1–5) and response time per question; four questionnaire
  items (1–7) and an optional comment; experience in reading such maps.

The order was fixed because seeing the evidence first would teach participants that some images cannot answer the
question, which would contaminate the first two blocks.

## Results

Pooled over the six participants (72 trials per block; 24 on open images; 36 with a wrong model answer):

| | Image alone | With model answer | With answer and GapCheck evidence |
|---|---|---|---|
| Correct answers | 48 / 72 (67%) | 38 / 72 (53%) | 60 / 72 (83%) |
| "Cannot tell" on open images | 9 / 24 | 9 / 24 | 19 / 24 |
| Same answer as a wrong model answer | 7 / 36 | 15 / 36 | 5 / 36 |
| Wrong answers given with confidence 4–5 | 17 / 72 | 24 / 72 | 7 / 72 |
| Median response time (s, mean over participants) | 22.7 | 24.3 | 18.9 |

In the first block the model's answer was not shown, so agreement with it there is coincidental. Questionnaire means
(1–7): trust in the model's answers 4.0, usefulness of GapCheck's evidence 5.7, difficulty of recognizing open
questions without help 5.2, wish to receive such checks with an AI assistant's answers 6.7. Per-participant means with
95% bootstrap intervals over participants are in [`study_summary.json`](study_summary.json); with six participants they
are rough, and the pooled counts above should be read first.

Unchecked model answers lowered accuracy below that achieved with the image alone, whereas checked answers raised it.
Because the last block also supplied a correct verdict and the order was fixed, the pilot suggests that participants
adopted checked answers; separating the effect of the evidence from that of a correct verdict requires a
counterbalanced study.

## Files

| File | Content |
|---|---|
| `study.html` | The study page as used (self-contained, images embedded, in Chinese). Open it in a browser; `?g=1` preselects a group. |
| `build_study.py` | Builds `study.html` from `stimuli.json`. |
| `stimuli.json` | The 36 questions: domain, threshold, correct answer, model answer, legend edges, and the map with and without the evidence overlay (base64 PNG); `blocks` lists the three image sets. |
| `responses/` | One file per participant: group, map-reading experience, 36 trials (question, block, answer, confidence, time, correct answer, model answer), questionnaire, start and end time. |
| `excluded/` | The excluded response. |
| `analyze_study.py` | Analysis; prints the tables and writes `study_summary.json`. |
| `study_summary.json` | Output of the analysis, including the participants' comments (in Chinese). |

```
python analyze_study.py
python build_study.py
```

The study page also recorded the browser's user-agent string; it has been removed from the released response files.
No names or contact details were collected.
