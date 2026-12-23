# 05 · IPO, KTO, ORPO, SimPO

## Beginner
These are relatives of DPO. Each changes one thing.

| Method | Needs pairs? | Needs reference model? | Main idea |
|---|---|---|---|
| IPO | yes | yes | aim for a fixed margin, to limit overfitting |
| KTO | **no**, only good/bad labels | yes | inspired by prospect theory |
| ORPO | yes | **no** | SFT and preference learning in one loss |
| SimPO | yes | **no** | length-averaged log-probability plus a margin |

## Intermediate: which to try?
- Only thumbs-up/down data: KTO.
- Starting from a base model, one training stage: ORPO.
- Memory limits: ORPO or SimPO.
- DPO pushes margins too far on easy data: IPO.

## Advanced
Results depend strongly on data, model and settings. Compare on your own evaluation set. Toy scores from this repo are not a ranking; hyperparameters were not tuned.

## Code
`code/compare.py` implements all four. These are compact teaching versions; use TRL for real training.

## Exercises
1. Sweep `tau`, `gamma` and `lam`.
2. For KTO, give 90% bad labels. What happens?

## Reading
IPO arXiv 2310.12036 · KTO 2402.01306 · ORPO 2403.07691 · SimPO 2405.14734.
