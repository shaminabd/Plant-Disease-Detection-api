# Effort estimate and sprint plan

Expert estimate per task (table 8.2), not yet calibrated by measured velocity. Assumed capacity: 3 people × 12 h/week × 18 weeks = 648 h. Planned tasks: 532 h (Shynggys 166 h, Mukhammedali 182 h, Alikhan 184 h); reserve 116 h (18%) for reviews, meetings and risks. Estimated labour value at an assumed 3,000 KZT/h: 1,596,000 KZT (not a cash expense). To balance load, the field photo set moves from Alikhan to Shynggys and consent/deletion to Mukhammedali.

## Backlog and sprints

| ID | Task (acceptance criterion) | Req. | Owner | h | Sprint | Needs |
|---|---|---|---|---|---|---|
| PLT-32 | FastAPI skeleton, OpenAPI contract, stubs, health (Contract merged; stubs answer) | NFR-15, FR-32 | Ali | 20 | S3 | - |
| PLT-33 | Docker Compose and CI (CI runs tests on each pull request) | NFR-14, NFR-18 | Ali | 14 | S3 | PLT-32 |
| PLT-34 | POST /diagnose around the PoC model (Photo returns top-3 or retake; API tests) | FR-05..08 | Shy | 14 | S3 | PLT-32 |
| PLT-35 | Source list with licences; question set (Each source has link and licence note) | FR-34, DR-12 | Muk | 20 | S3 | - |
| PLT-36 | Database, authentication (Two-account access test passes) | FR-01, FR-02 | Ali | 28 | S4 | PLT-32 |
| PLT-37 | Fine-tune 3 models with augmentation (GPU) (Metrics and split file committed) | DR-01..07 | Shy | 36 | S4-S5 | PLT-24 |
| PLT-38 | Lookup-table baseline (Advice for listed classes) | FR-21 | Muk | 12 | S4 | PLT-35 |
| PLT-39 | Indexing into pgvector; embedding and LLM test (Retrieval test passes in kk, ru, en) | FR-35, DR-10 | Muk | 32 | S5 | PLT-35 |
| PLT-40 | History and photo storage (History and delete tests pass) | FR-12, FR-23..26 | Ali | 24 | S5 | PLT-36 |
| PLT-41 | Own field photo set, second labeller (At least 100 labelled photos) | DR-04 | Shy | 18 | S4-S6 | - |
| PLT-42 | PWA shell, login, history screens (Works at 360 px) | FR-28, FR-29 | Ali | 28 | S6 | PLT-40 |
| PLT-43 | Rejection rules, calibration (M4 table; threshold recorded) | FR-08..10 | Ali | 18 | S6 | PLT-37 |
| PLT-44 | Grad-CAM heatmap (Heatmap in response) | FR-11 | Shy | 16 | S6 | PLT-37 |
| PLT-45 | RAG and POST /recommend (Every advice item has a reference) | FR-13..22 | Muk | 36 | S6-S7 | PLT-39 |
| PLT-46 | Scan and result screens (Demo on a phone) | FR-04, FR-07 | Shy | 24 | S7 | PLT-34 |
| PLT-47 | Advice screen; kk/ru/en texts; AI mark (Three languages shown) | FR-03, FR-17, NFR-22 | Muk | 22 | S7 | PLT-45 |
| PLT-48 | Integration, consent and account deletion (End-to-end scenario works) | NFR-21 | Muk | 10 | S8 | PLT-42 |
| PLT-49 | Integration of modules (diagnosis, advice) (Photo to advice in one flow) | FR-13 | Shy | 10 | S8 | PLT-45 |
| PLT-50 | Model evaluation M1-M7 (Report in docs) | DR-05..09 | Shy | 18 | S8 | PLT-43 |
| PLT-51 | Advice evaluation M9-M10 (Two reviewers, agreement reported) | DR-10, DR-11 | Muk | 20 | S8-S9 | PLT-45 |
| PLT-52 | End-to-end, load, security, usability tests (M8, M11-M13 recorded) | NFR-03, NFR-07 | Ali | 22 | S9 | PLT-48 |
| PLT-53 | Thesis chapter: model (Draft reviewed) | - | Shy | 30 | S9-S11 | PLT-50 |
| PLT-54 | Thesis chapter: recommendations (Draft reviewed) | - | Muk | 30 | S9-S11 | PLT-51 |
| PLT-55 | Thesis chapter: implementation and testing (Draft reviewed) | - | Ali | 30 | S9-S11 | PLT-52 |

## Weekly plan

| Week of | Plan | Week of | Plan |
|---|---|---|---|
| 28.12 | Commit PoC, tag; API contract; CI; source list | 01.03 | Advice screen, languages · M3 features (07.03) |
| 04.01 | Skeleton, stubs, /diagnose · M1 (10.01) | 08.03 | Integration; consent and deletion |
| 11.01 | Auth and database; fine-tuning set-up; field photos | 15.03 | Model evaluation · M4 integrated MVP (21.03) |
| 18.01 | Fine-tuning runs; lookup-table baseline | 22.03 | Advice evaluation; end-to-end tests |
| 25.01 | Indexing; history and storage | 29.03 | Usability and security checks · M5 (04.04) |
| 01.02 | Embedding and LLM test · M2 model chosen (07.02) | 05.04 | Fix findings; thesis chapters |
| 08.02 | PWA shell; rejection rules | 12.04 | Thesis chapters · M6 draft (18.04) |
| 15.02 | Grad-CAM; RAG pipeline | 19.04 | Supervisor review and corrections |
| 22.02 | /recommend; scan and result screens | 26.04 | Buffer; demo rehearsal; defence preparation |

External dependencies: GPU time (Colab or Kaggle) for PLT-37; permission to use sources (PLT-35); LLM and embedding choice (PLT-39); supervisor review; defence dates, not announced yet.
