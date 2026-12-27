# Risk register

P: L = 0.1, M = 0.3, H = 0.6 (0.9 for R1, already observed). Impact L/M/H. Cost = extra hours × 3,000 KZT + extra cash if the risk occurs; expected value EV = P × cost. Rates and amounts are assumptions.

| ID | Description | P | I | Cost, KZT | EV, KZT | Owner | Response |
|---|---|---|---|---|---|---|---|
| R1 | Model fails on field photos | H | H | 180,000 | 162,000 | Shy | Field photos added to training 12.2026: PlantDoc accuracy 29% to 59%. Unsure photos are rejected (ADR-006). Next: own field photos, three seeds; then estimate P again |
| R2 | Too few labelled field photos | M | H | 60,000 | 18,000 | Shy | Match classes; second labeller |
| R3 | Data leakage train/test | M | H | 36,000 | 10,800 | Shy | Split file, duplicate check, seeds |
| R4 | Unsupported dosage in advice | M | H | 72,000 | 21,600 | Muk | Passages only; manual review; disclaimer |
| R5 | Weak Kazakh retrieval or answers | M | M | 72,000 | 21,600 | Muk | Early kk test; translate query |
| R6 | LLM limits or outage | M | M | 36,000 | 10,800 | Muk | Provider by configuration; lookup fallback |
| R7 | Licence forbids a source or dataset | M | M | 48,000 | 14,400 | Muk | Record licence before use. PlantWild (CC BY-NC-ND) and PlantSeg (CC BY-NC): study use only, no photos published |
| R8 | No GPU or slow training | M | M | 63,000 | 18,900 | Shy | Free GPU first; small models; paid month |
| R9 | CPU inference over 10 s | L | M | 24,000 | 2,400 | Shy | ONNX; smaller model |
| R10 | Scope grows | H | M | 120,000 | 72,000 | Shy | MoSCoW; review at milestones |
| R11 | Member absent or overloaded | M | M | 90,000 | 27,000 | Ali | Deputies; review; board |
| R12 | Personal data or secret leak | L | H | 90,000 | 9,000 | Ali | Private bucket; secret scan in CI |
| R13 | Users distrust the result | M | M | 48,000 | 14,400 | Ali | Top-3, sources, usability test |
| R14 | No continuous work visible (occurred Nov–Dec) | H | M | 60,000 | 36,000 | Ali | Weekly commits and board update |
| R15 | Financial: LLM API cost exceeds budget (10,000 KZT) | M | M | 20,000 | 6,000 | Muk | Spending limit; caching; fallback |
| R16 | Financial: paid hosting needed for demo | M | L | 22,000 | 6,600 | Ali | Local Docker demo as backup |
| R17 | A dependency is no longer maintained (occurred 12.2026: official MinIO images removed) | M | M | 24,000 | 7,200 | Ali | Maintained image; only the S3 API is used, so the server can be replaced |
| R18 | AI-written code or texts that the team cannot explain or that are wrong | M | H | 90,000 | 27,000 | All | Owner reads and explains each module; second reviewer; native-speaker check; AI log |

Total expected value: 485,700 KZT (about 162 h equivalent), which exceeds the reserve of 116 h by about 46 h. Response: cut Should items at M3, or raise the load to 13 h per person per week (+54 h). Review at every milestone.
