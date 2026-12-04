# Goalie Analytics

Computer vision for **youth hockey goalie reports** from ordinary game video: shots, saves,
goals against, rebound outcomes, goalie changes and positioning, per goalie and per game.

Work so far covers the first building block, finding and following the puck: detection,
self-training, a tracker and a held-out evaluation. Goalie events will build on it.

**Demo video:** [75 s overlay on a pro game](https://github.com/egor5ka/goalie-analytics/releases/download/demo/demo_pro_75s.mp4)
(USA vs Latvia, 2023 IIHF Worlds). Yellow ring = tracked puck, orange dashed ring = interpolated
gap, red dot = raw detection, green box = goalie. Demos use non-youth footage only (see Data policy).

## What it does today

```
game video ──► puck/goalie detector (YOLO, fine-tuned)
           ──► camera shift per frame (phase correlation)
           ──► puck tracker (Viterbi over detections)
           ──► overlay video
```

- **Detector.** Starts from the public HockeyAI YOLO model, fine-tuned on Roboflow puck datasets
  and on our labeled youth games. A **self-training** round adds pseudo-labels: the model and
  tracker label pucks on unlabeled games, and only confident, moving, unambiguous tracks are kept
  (18 of 20 checked pseudo-labels were correct).
- **Tracker.** A frame-level Viterbi search over the top detections in each frame, with a
  "no puck" state. Its motion model is camera-compensated constant velocity, and it allows
  sudden direction changes (shots, deflections). Detections that stay still in world
  coordinates, such as logos and rink markings, are penalised. Short gaps are interpolated.
  The older tracklet-chain tracker is still available for comparison.
- **Evaluation.** Splits are always **by game**, never by frame. Two folds train on some games
  and test on the others. Results come with Wilson confidence intervals and paired McNemar tests.

## Results

**Held-out youth games** (5 games, 300 hand-labeled frames: 114 with a visible puck, 186 without):

| detector | tracker | params | puck found (of 114) | false pucks |
|---|---|---|---|---|
| fine-tuned | chain | default | 64 | 35 |
| fine-tuned | Viterbi | leave-one-game-out | 73 | 17 |
| self-trained | Viterbi | leave-one-game-out | 74 | 18 |

A false puck is a puck output on a frame with no puck, or at the wrong place. Nearly all of the
gain comes from the new tracker; on these games self-training is on par with the fine-tuned model.

**Outside test set** (ice-metrica on Roboflow: 4,794 images after deduplication, dHash
near-duplicate check against the Roboflow training sets). AP uses a centre-distance match; the
false-puck rate counts images without a puck that get a detection at conf ≥ 0.25:

| model | AP | false-puck rate |
|---|---|---|
| HockeyAI base | 0.41 | 0.45 |
| fine-tuned (folds A / B) | 0.41 – 0.44 | 0.19 |
| self-trained (fold A / B) | 0.48 / 0.44 | – |

## Video formats

| format | example | notes |
|---|---|---|
| `broadcast` | moving operator camera, score bar | camera motion compensated; score bar OCR can confirm goals |
| `tracking` | wide camera that slowly pans with play | small players, needs rink registration for positioning |
| `fixed` | static rink camera (LiveBarn-style) | stable geometry, small players |
| `behind_net` | camera behind the goal | best goalie view, one end only |

## Quick start

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp footage/sources.example.csv footage/sources.csv   # then add your own games
.venv/bin/python -m unittest discover -s tests          # 242 unit tests, synthetic inputs only
```

Run on a clip (`footage/clips/<id>_sample.mp4`):

```bash
.venv/bin/python src/puck_detect.py <id> --start 0 --seconds 60 --weights models/self/puck_ft_A.pt --tag selfA
.venv/bin/python src/puck_track.py render <id> --start 0 --seconds 60 --tag selfA
```

The output is `reports/feasibility/<id>_puck_track_selfA.mp4`. In the overlay, a yellow ring is
the tracked puck, an orange dashed ring is an interpolated gap, a red dot is a raw detection
and a green box is the goalie.

Evaluate on the hand labels. Each game is scored by the fold model that did not train on it:
fold A trains on v1 v3 v5, fold B on v2 v4.

```bash
.venv/bin/python src/puck_detect.py v2 v4 --labeled --weights models/self/puck_ft_A.pt --tag selfA
.venv/bin/python src/puck_detect.py v1 v3 v5 --labeled --weights models/self/puck_ft_B.pt --tag selfB
.venv/bin/python src/puck_track.py eval --fold selfA=v2,v4 --fold selfB=v1,v3,v5 --name self   # default params
.venv/bin/python src/puck_track.py tune --fold selfA=v2,v4 --fold selfB=v1,v3,v5 --name self   # leave-one-game-out
.venv/bin/python src/puck_track.py compare reports/feasibility/puck_track_eval_ctrl.json reports/feasibility/puck_track_eval_self.json   # after the same eval with --name ctrl
```

Training runs on a GPU machine over ssh (`src/remote_train.sh push|start|status|fetch|clean`).

## Repository layout

```
src/        pipeline scripts (download, sampling, labeling GUIs, detection, tracking, training, eval)
tests/      unit tests (stdlib unittest, tiny synthetic inputs)
tags/       hand labels per test video (kept local, not in the repo)
footage/    sources.example.csv; the real sources.csv and all videos stay local
.claude/    agent and skill definitions used to build this project with Claude Code
```

Model weights, datasets, video and frames are git-ignored.

## Data policy

The test footage is youth hockey and is used for **internal testing only**. The game list, the
hand labels, and all video, frames and crops from it stay off this repository; the numbers above
were measured on them locally. Player and goalie identification is **vision-only** (jersey number,
appearance, tracking), never from audio or commentary.

## Roadmap

1. Shot and save detection from the puck track and goalie box.
2. Rebound classification (controlled / slot / corner / goal on rebound).
3. Goalie change detection.
4. Rink registration for positioning (depth, angle to puck, post coverage).
