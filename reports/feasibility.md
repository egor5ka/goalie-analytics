# Phase 0 feasibility report

| id | format | goalie visible | median goalie height (px) | YOLO person recall on goalie box (IoU≥0.5 / ≥0.3) | number readable | puck visible | puck within 2 goalie heights | camera (still pairs %, 1-frame motion %) | sharpness | score bar read | clock consistent | goals matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 | broadcast | 14/30 (47%, 95% CI 30–64%) | 225 | 7/14 (50%, 95% CI 27–73%) / 9/14 (64%) | 3/14 (21%, 95% CI 8–48%) | 12/30 (40%, 95% CI 25–58%) | 0/14 (0%, 95% CI 0–22%) | moving (still 9%, 1-frame 0.4%) | 2074 (1953) | not run | not run | not run |
| v2 | broadcast | 11/30 (37%, 95% CI 22–54%) | 119 | 8/11 (73%, 95% CI 43–90%) / 11/11 (100%) | 2/11 (18%, 95% CI 5–48%) | 15/30 (50%, 95% CI 33–67%) | 0/11 (0%, 95% CI 0–26%) | moving (still 3%, 1-frame 0.2%) | 1145 (1808) | not run | not run | not run |
| v3 | tracking | 23/30 (77%, 95% CI 59–88%) | 115 | 6/23 (26%, 95% CI 13–46%) / 18/23 (78%) | 3/23 (13%, 95% CI 5–32%) | 13/30 (43%, 95% CI 27–61%) | 4/23 (17%, 95% CI 7–37%) | moving (still 1%, 1-frame 0.2%) | 1662 (768) | – | – | – |
| v4 | tracking | 26/30 (87%, 95% CI 70–95%) | 158 | 13/26 (50%, 95% CI 32–68%) / 23/26 (88%) | 4/26 (15%, 95% CI 6–34%) | 11/30 (37%, 95% CI 22–54%) | 4/26 (15%, 95% CI 6–34%) | moving (still 2%, 1-frame 0.1%) | 1799 (1835) | – | – | – |
| v5 | behind_net | 30/30 (100%, 95% CI 89–100%) | 435 | 25/30 (83%, 95% CI 66–93%) / 27/30 (90%) | 2/30 (7%, 95% CI 2–21%) | 2/30 (7%, 95% CI 2–21%) | 2/30 (7%, 95% CI 2–21%) | mixed/cuts (still 68%, 1-frame 0.0%) | 779 (1458) | – | – | – |

## Definitions

- **goalie visible**: labeled frames with goalie_visible=1 / labeled frames (n labeled: v1=30, v2=30, v3=30, v4=30, v5=30). Labeled frames are about 20 s apart, so they rarely catch shot moments. Intervals are 95% Wilson score intervals.
- **median goalie height (px)**: median of (y2 - y1) of the labeled goalie box over visible frames with a box, original pixels (n visible: v1=14, v2=11, v3=23, v4=26, v5=30).
- **YOLO person recall on goalie box**: among visible frames with a goalie box, share where the best IoU against any YOLO11m person box (conf 0.25, labeled frames only) is >= 0.5, then >= 0.3 (n: v1=14, v2=11, v3=23, v4=26, v5=30).
- **number readable**: number_readable=1 / goalie-visible frames, judged at the labeling tool's view scale (1080p frames are shown at about 0.83x) (n visible: v1=14, v2=11, v3=23, v4=26, v5=30).
- **puck visible**: puck_visible=1 / all labeled frames (n: v1=30, v2=30, v3=30, v4=30, v5=30).
- **puck within 2 goalie heights**: among visible-goalie frames with a box, puck_visible=1 and the puck within 2 x goalie box height of the box center (n: v1=14, v2=11, v3=23, v4=26, v5=30).
- **camera**: ORB (1000 features) + RANSAC partial affine between consecutive frames 2 s apart (640 px wide, grayscale, score bar and top/bottom 8% masked); motion is the displacement of the frame center as % of width. A pair is valid with >= 30 RANSAC inliers and inlier ratio >= 0.3. Still pairs % = valid pairs with motion < 0.5% / all 299 pairs; `fixed` if >= 80%, `moving` if <= 20%, else `mixed/cuts`. 1-frame = median center motion over about 20 consecutive-frame pairs of the video clip.
- **sharpness**: median Laplacian variance of grayscale frames downscaled to 640 px wide (all 300 frames); in brackets the median over labeled goalie crops at original resolution.
- **score bar read**: `read_pct` from `<id>_scorebar.json` (shown whenever the file exists).
- **clock consistent**: `clock_consistent_pct` from `<id>_scorebar.json`; `–` when it is undefined.
- **goals matched**: matched / known goals in the sample window (misses, false positives) from `goal_match` in `<id>_scorebar.json`.
- A value is **borderline** when it is within 2 frames of a threshold used under "What this means" (YOLO >= 80%, number readable < 30%).
- `–` = not applicable; `not labeled` = no labels; `not run` = input file missing.

## What this means

### broadcast

- Looks easy: median goalie height 172 px >= 80 px, enough pixels to try jersey OCR and pose.
- Looks hard: YOLO recall at IoU 0.5 is 15/25 (60%) < 80%, needs fine-tuning or a goalie-specific detector.
- Looks hard: number readable 5/25 (20%) < 30%, goalie change by jersey needs another cue.
- Looks hard: v1 moving (still 9%), v2 moving (still 3%); needs rink registration before positioning.

### fixed

- No videos of this format.

### tracking

- Looks easy: median goalie height 136 px >= 80 px, enough pixels to try jersey OCR and pose.
- Looks hard: YOLO recall at IoU 0.5 is 19/49 (39%) < 80%, needs fine-tuning or a goalie-specific detector.
- Looks hard: number readable 7/49 (14%) < 30%, goalie change by jersey needs another cue.
- Looks hard: v3 moving (still 1%), v4 moving (still 2%); needs rink registration before positioning.

### behind_net

- Looks easy: median goalie height 435 px >= 80 px, enough pixels to try jersey OCR and pose.
- Looks easy: YOLO recall at IoU 0.5 is 25/30 (83%) >= 80%, pretrained detection is enough to start (borderline).
- Looks hard: number readable 2/30 (7%) < 30%, goalie change by jersey needs another cue.
- Looks hard: camera not consistently fixed (v5 mixed/cuts (still 68%)); needs cut detection and rink registration before positioning.
