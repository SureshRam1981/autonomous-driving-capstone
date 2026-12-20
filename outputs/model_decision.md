## Deployment decision
**Chosen model: Approach 2: MobileNetV2.**

| rule | result |
|---|---|
| 1. at most about 2 s per image on CPU | 4390 ms per image |
| 2. best on macro F1 and mean IoU (mAP if Approach 3 passes) | macro F1 0.374, mean IoU 0.120 |
| 3. fits the hosting plan | 25.7 MB. The file is under 100 MB, so it goes into the GitHub repo (rule 3). |
