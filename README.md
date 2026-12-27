# Plant Disease AI

**Development of an AI-Powered Plant Disease Detection and Treatment Recommendation System.** Diploma project, 2026-2027. "Plant Disease AI" is the short name of the project and of the repositories. In the application interface the product is called **ÖSIM-AI**.

The user takes a photo of a plant leaf. The system names the most likely disease, shows how confident it is and where on the leaf it looked, and then gives treatment and prevention advice with links to the sources.

## Table of contents

1. [Overview](#overview)
  (links to the repositories, Qadam and documentation are in [Links](#links))
2. [Problem, users, expected outcomes](#problem-users-expected-outcomes)
3. [Scope](#scope)
4. [Technology stack](#technology-stack)
5. [How AI is used](#how-ai-is-used)
6. [Architecture](#architecture)
7. [Repository structure](#repository-structure)
8. [Getting started](#getting-started)
9. [User guide](#user-guide)
10. [API overview](#api-overview)
11. [Testing and evaluation](#testing-and-evaluation)
12. [Team and responsibilities](#team-and-responsibilities)
13. [Project management](#project-management)
14. [Project status](#project-status)
15. [Data, licences and limitations](#data-licences-and-limitations)



## Overview

Plant Disease AI is a web application. It can be installed as a PWA and works from a phone browser. It helps growers recognise plant diseases from a photo of a leaf, fruit or ear and decide what to do next. The interface and the advice are available in Kazakh, Russian and English.

It has two AI parts:

1. **Image classifier.** A convolutional neural network (CNN) trained on laboratory photos ([PlantVillage](https://github.com/spmohanty/plantvillage-dataset)) and field photos (PlantWild, PlantSeg) and tested on other field photos (PlantDoc). It recognises the crop and the disease.
2. **Recommendation engine.** Retrieval-Augmented Generation (RAG). It searches a knowledge base of agronomic sources and writes advice only from the passages it found, with links to those sources.

Everything else (accounts, storage, history, the web interface) is ordinary software.

## Problem, users, expected outcomes

**Problem.** Plant diseases cause large crop losses, and people without agronomic training find it hard to spot them early. Many existing apps give only a label, do not cite sources for their advice, and use models trained on lab images that work worse on real field photos.

**Target users.** Small farmers, home and greenhouse gardeners, agronomy students and agronomists who need a quick first assessment.

**Expected outcomes.**

- A working prototype of the full path: photo, diagnosis, advice with sources.
- A measured comparison of several image models on lab data and on field data.
- A recommendation module where every piece of advice has a source that can be checked.
- Written requirements, architecture and evaluation results.



## Scope

**In scope (MVP)**

- Upload or capture a photo of a leaf, fruit or ear and classify crop and disease (84 classes: 23 crops, 63 diseases, 21 healthy).
- Show the top 3 predictions with confidence and a Grad-CAM heatmap.
- Ask for a new photo when confidence is low or there is no plant on the photo.
- Treatment and prevention advice with sources (RAG).
- User accounts and diagnosis history.
- A guide to all 63 diseases with search, readable without a photo.
- Optional choice of the crop before a scan, a "was this helpful" mark, a light and a dark theme.
- Interface and advice in Kazakh, Russian and English. Sources stay in their original language, the advice is generated in the language chosen by the user, and every reference links to the original source.
- Evaluation on lab and field test sets, and a demo-based usability check with the supervisor.

**Out of scope (future work)**

- Crops and diseases outside the training classes.
- Native mobile apps, offline use (including an offline photo queue) and offline inference on the device.
- Pest and nutrient-deficiency detection, drone or satellite images.
- Geo-tagging, outbreak maps, field-level history and an expert review panel (suggested in the interviews).
- Exact dosage per hectare and rules by crop growth stage. Dosages and safety intervals are shown only when the cited source states them.



## Technology stack


| Layer               | Technology                                                                                            |
| ------------------- | ----------------------------------------------------------------------------------------------------- |
| ML and data         | Python, PyTorch, timm, scikit-learn, Jupyter; own GPU (Docker), Google Colab or Kaggle                |
| Experiment tracking | Weights & Biases                                                                                      |
| Model serving       | ONNX, ONNX Runtime                                                                                    |
| Backend             | Python, FastAPI, Pydantic, SQLAlchemy, Alembic                                                        |
| Database            | PostgreSQL with pgvector                                                                              |
| File storage        | MinIO (S3-compatible; maintained Chainguard image, the original images are no longer published)       |
| Recommendations     | sentence-transformers (multilingual E5), pgvector search, any LLM with an OpenAI-compatible API       |
| Frontend            | React, TypeScript, Vite, PWA                                                                          |
| DevOps              | Docker, Docker Compose, GitHub Actions                                                                |
| Testing             | pytest, Vitest, Playwright                                                                            |
| Project management  | Qadam, GitHub (branches and pull requests)                                                            |




## How AI is used



### 1. Disease recognition (computer vision)

- **Models.** Transfer learning: we do not train any model from scratch, we fine-tune CNNs pretrained on ImageNet. We compare at least three: ResNet50 (baseline), EfficientNet-B0 and MobileNetV3. ViT-Small or ConvNeXt-Tiny are optional.
- **Training data.** PlantVillage: 54,306 images in 38 classes (14 crops, 26 diseases, plus healthy leaves), up to 400 photos per class. Leaves are cut out and put on other backgrounds during training. Field photos: 12,647 training photos of 80 classes from PlantWild and PlantSeg, including fruits and ears. Train, validation and test sets are split so that photos of the same leaf never end up in different sets. Otherwise the metrics look better than they really are.
- **Real-world check.** A separate field test set (PlantDoc and our own photos) shows how well the model works outside the lab. It is never used for training or for choosing the model. Only classes that exist in both the training data and the field data are used for this test.
- **Explainability.** Grad-CAM heatmaps show which parts of the leaf influenced the prediction.
- **Unclear input.** If confidence is below a threshold, or the image is not a leaf, the app asks for a better photo instead of guessing.
- **Deployment.** The best model is exported to ONNX and run in the FastAPI backend with ONNX Runtime. A CPU is enough. ONNX Runtime does not give gradients, so the Grad-CAM heatmap is computed with PyTorch for the selected model.



### 2. Treatment recommendations (RAG)

1. **Knowledge base.** Agronomic sources that can be cited: extension guides, review articles, official recommendations. Each document is split into chunks, converted to embeddings and stored in PostgreSQL (pgvector).
2. **Retrieval.** For the diagnosed crop and disease, the system finds the most relevant chunks.
3. **Generation.** An LLM writes the advice using only the retrieved chunks and adds references. If nothing relevant is found, the system says so and does not make up advice. The advice is written in the language chosen by the user (Kazakh, Russian or English).
4. **Baseline.** A simple lookup table (disease to treatment) without an LLM is kept for comparison, so we can show what RAG adds.



### What is not done by AI

Authentication, file storage, history and access control are regular backend code.

## Architecture

```mermaid
flowchart LR
    subgraph Offline
        DS[Datasets: PlantVillage, PlantDoc, own photos] --> TR[Training and evaluation: PyTorch, timm]
        TR --> EX[ONNX export and metrics]
        SRC[Knowledge sources] --> IDX[Chunking and embeddings]
    end

    subgraph Online
        UI[Client: React PWA] -->|photo| API[FastAPI backend]
        API --> DIAG[Diagnosis: ONNX Runtime and Grad-CAM]
        API --> REC[Recommendations: RAG and LLM]
        API --> DB[(PostgreSQL + pgvector)]
        API --> FS[(MinIO: photos)]
        REC -->|vector search| DB
    end

    EX --> DIAG
    IDX --> DB
```



**Request flow**

1. The client sends a photo to `POST /diagnose`. The backend saves the image in MinIO.
2. The diagnosis module returns the top 3 classes, the confidence and a heatmap, or a "retake photo" answer.
3. If the diagnosis is accepted, the client calls `POST /recommend` with the `diagnosis_id` (the backend reads the crop, disease and language from the saved diagnosis). The recommendation module finds passages in the knowledge base and generates an answer with sources.
4. Both results are saved in the user's history. The user can delete an entry (its photo is removed). The user can mark a result as helpful or not (FR-27); the mark is only stored, the model does not learn from it.



## Links


| Resource                   | Link                                                                                                                                                                                                                                        |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Backend and ML repository  | [Plant-Disease-Detection-api](https://github.com/shaminabd/Plant-Disease-Detection-api)                                                                                                                                                     |
| Frontend repository        | [Plant-Disease-Detection-web](https://github.com/shaminabd/Plant-Disease-Detection-web)                                                                                                                                                     |
| Task tracker (Qadam board) | [Project board](https://qadam.ozimiz.kz/project/ffd2ef95-6598-4e66-973a-cda6251457a0/board)                                                                                                                                                 |
| Project documentation      | [docs/](https://github.com/shaminabd/Plant-Disease-Detection-api/tree/main/docs) in the API repository (proposal, evidence of relevance, literature review, comparisons, requirements, architecture, verification plan) |




## Repository structure

The project lives in two repositories (see [Links](#links)). The tree below shows the logical layout: `backend/`, `ml/`, `knowledge-base/`, `docs/` and `tests/` belong to the API repository, and `frontend/` is the web repository.

```text
Plant-Disease-Detection-api/
├── docker-compose.yml      # PostgreSQL + pgvector, MinIO, backend
├── .env.example            # placeholders only, never real secrets
├── backend/
│   ├── app/api/            # endpoints: auth, diagnose, recommend, history, health
│   ├── app/diagnosis/      # photo checks, ONNX Runtime, Grad-CAM
│   ├── app/recommendation/ # indexer, retrieval, LLM and its checks, lookup table
│   ├── alembic/            # database migrations
│   └── openapi.json        # API contract
├── ml/
│   ├── poc/                # proof of concept from PA2
│   └── training/           # download, fine-tuning, ONNX export, results, notebook
├── knowledge-base/         # sources, lookup table (kk, ru, en), test questions
├── docs/                   # requirements, architecture, ADRs, diagrams, planning, AI log
├── tests/                  # pytest
└── .github/workflows/ci.yml
```

Large files (datasets, model weights) are not committed. How to get the data and train or install the model is described in [ml/README.md](ml/README.md).

## Getting started

**Requirements:** Git, Docker with Docker Compose, Node.js 22 or newer. For training: an NVIDIA GPU is recommended.

**Run the application**

```bash
git clone https://github.com/shaminabd/Plant-Disease-Detection-api.git
cd Plant-Disease-Detection-api
cp .env.example .env          # then fill in the passwords and JWT_SECRET
docker compose up --build
```

This starts the backend, PostgreSQL with pgvector and MinIO, applies the migrations and indexes the knowledge base. The first start downloads the embedding model (about 0.5 GB). The API documentation is at `http://localhost:8000/docs`.

**Model files.** Put `classifier.onnx`, `classifier.pt` and `classifier.json` into `models/` (from a teammate or trained with [ml/README.md](ml/README.md)) and restart the backend. Without them everything except `/diagnose` works, and `/diagnose` answers 503.

**Language model.** Optional. Set `LLM_BASE_URL`, `LLM_MODEL` and, if needed, `LLM_API_KEY` in `.env`; examples are in `.env.example`. Without it the advice comes from the lookup table.

**Run the frontend in development mode**

```bash
git clone https://github.com/shaminabd/Plant-Disease-Detection-web.git
cd Plant-Disease-Detection-web
npm install
npm run dev
```

**Train the models:** see [ml/README.md](ml/README.md).

**Run the tests**

```bash
docker compose up -d db
docker compose exec db createdb -U plant plant_test
docker compose run --rm -v "$PWD:/repo" -w /repo --entrypoint sh backend \
  -c 'TEST_DATABASE_URL="${DATABASE_URL}_test" python -m pytest'
```

The tests empty the `plant_test` database and never touch the main one. Without `TEST_DATABASE_URL` the API tests are skipped. The web tests are described in the web repository.



## User guide

1. Open the app, choose the language (Kazakh, Russian or English), and register or log in. Agree to the processing of photos before the first scan.
2. Press **Scan**. Take a photo of one leaf or upload an existing photo. For the best result, use daylight, keep the leaf in focus and let it fill most of the frame.
3. Read the result: the crop, the most likely disease, the confidence and the heatmap that shows where the model looked. Two alternative diagnoses are shown as well.
4. If the app asks you to retake the photo, the image was unclear or did not show a leaf. Try again with better light.
5. Open **Recommendations** to see treatment and prevention steps. Each item has a link to its source.
6. Earlier diagnoses are in **History**, where they can be opened and deleted.
7. In **Account** you can change the consent or delete the account with all photos and history.



## API overview

The full contract is [backend/openapi.json](backend/openapi.json); a test checks that it matches the code.


| Method             | Endpoint                                             | Purpose                                                        |
| ------------------ | ---------------------------------------------------- | -------------------------------------------------------------- |
| POST               | `/api/v1/auth/register`, `/api/v1/auth/login`        | Create an account and log in                                   |
| GET, PATCH, DELETE | `/api/v1/auth/me`                                    | Profile, language and consent, delete the account and all data |
| POST               | `/api/v1/diagnose`                                   | Upload a photo, get the top 3 and a heatmap, or "retake"       |
| POST               | `/api/v1/recommend`                                  | Get advice with sources for a `diagnosis_id`                   |
| GET                | `/api/v1/history`, `/api/v1/history/{id}`            | List the user's diagnoses, open one                            |
| GET                | `/api/v1/history/{id}/photo`, `.../{id}/heatmap`     | Images, only for their owner                                   |
| PATCH              | `/api/v1/history/{id}`                               | Mark a result as helpful or not                                |
| GET                | `/api/v1/guide`, `/api/v1/guide/{disease_class}`     | Diseases of the knowledge base; one disease with its sources   |
| DELETE             | `/api/v1/history/{id}`                               | Delete a diagnosis and its photo                               |
| GET                | `/api/v1/health`                                     | Check that the service is running                              |


`POST /diagnose` also accepts an optional `crop` (an id from `GET /guide`): then only the diseases of this crop are compared (ADR-007).

All endpoints except register, login and health require a login token.

## Testing and evaluation

- **Automated tests:** pytest (backend with a real PostgreSQL, ML utilities) and Vitest run in CI on every pull request. The Playwright scenario needs the trained model and is run by hand.
- **Results so far:** EfficientNet-B0 is right on 97.8% of lab photos, 72.2% of our field test photos and **59.1% of PlantDoc photos**, which took no part in training (28.7% before field photos were added, 17-21% in the proof of concept). The confidence rule answers 72% of the PlantDoc photos, and 69% of those answers are correct; for the others the app asks for a new photo. Photos without a plant: 98.5% rejected; dark and blurred: 100% (artificial cases). Details: [ADR-003](docs/adr/ADR-003-backbone.md), [ADR-006](docs/adr/ADR-006-rejection-rules.md), [notebook](ml/training/evaluation.ipynb). A diagnosis takes about 0.1 s on a 16-thread PC, and 50 requests from 5 parallel users were all answered in under 0.5 s. Retrieval without the disease filter is weak in Kazakh (33% of questions, [ADR-005](docs/adr/ADR-005-embeddings-and-llm-client.md)).
- **When the user names the crop**, the first answer is right on 71.2% of PlantDoc photos instead of 58.0% (field test: 85.8% instead of 72.1%). This is the best case: the right crop was named for every photo. If a wrong crop is named, about 1 photo in 10 still gets a diagnosis (ADR-007).
- **Model metrics:** accuracy, macro-F1, recall per class, confusion matrix and calibration (ECE), on the lab test set and on the field set. The ResNet50 baseline is trained first, and numerical targets are set after its results.
- **Other measurements:** rejection of non-leaf and low-quality photos, CPU time per diagnosis, and faithfulness of Kazakh and Russian answers (a sample reviewed by team members). Details are in the verification plan.
- **Recommendation quality:** share of answers with valid citations, faithfulness to the sources (manual review on a fixed set of questions), retrieval hit rate. The baseline is the lookup table without an LLM.
- **Usability check:** scripted demo scenarios (photo, diagnosis, advice) walked through with the supervisor. Problems are logged as tasks.



## Team and responsibilities

**Members:** Shynggys (Abdullayev Shynggys), Mukhammedali (Kalen Mukhammedali), Alikhan (Orynbasarov Alikhan).

**Principle.** The work is not split into "one person does backend, another frontend, a third AI". Each member owns one feature and builds it through all layers: AI and data, backend, frontend, tests. This way everyone works on AI, backend and frontend, and everyone can explain a complete part of the system at the defense. Every pull request is reviewed by another team member, and every module has a deputy.

### Who does what


| Layer          | Shynggys: Diagnosis                                                                                            | Mukhammedali: Recommendations                                                                                                             | Alikhan: Platform and reliability                                                                         |
| -------------- | -------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| **AI / data**  | Dataset split without leakage; train and compare ResNet50, EfficientNet-B0, MobileNetV3; Grad-CAM; ONNX export | Knowledge base from cited sources; chunking and embeddings; RAG pipeline with citations; lookup-table baseline; answer-quality evaluation | Field photo test set; rejection of low-confidence and "not a leaf" photos; model evaluation on field data |
| **Backend**    | Inference service; `POST /diagnose`                                                                            | Retrieval and generation service; `POST /recommend`                                                                                       | FastAPI skeleton, PostgreSQL schema, authentication, photo storage (MinIO), `GET /history`, Docker, CI    |
| **Frontend**   | Photo upload screen; result screen with confidence and heatmap                                                 | Recommendations screen with clickable sources and disclaimer; KZ/RU/EN texts                                                                 | App shell and routing, PWA setup, login, register and history screens                                     |
| **Tests**      | Model tests, `/diagnose` API tests                                                                             | Retrieval and citation tests, `/recommend` API tests                                                                                      | End-to-end tests, CI pipeline, auth and storage tests                                                     |
| **Documents**  | Thesis chapter "Model and experiments"                                                                         | Thesis chapter "Recommendation module"                                                                                                    | Thesis chapter "Implementation and testing"                                                               |
| **Deputy for** | Recommendations                                                                                                | Platform                                                                                                                                  | Diagnosis                                                                                                 |




### How the parts fit together

The three parts are developed in parallel and connect through agreed API contracts (OpenAPI files in `backend/`), so nobody waits for another person's code.

1. Alikhan builds the platform: users, database, storage, history.
2. Shynggys's `/diagnose` returns the diagnosis (disease and confidence).
3. Mukhammedali's `/recommend` takes that diagnosis and returns advice with sources.
4. Alikhan's history stores both results, and the screens of all three are combined into one app.

Until the real model and the RAG pipeline are ready, each part works against a stub that returns an answer in the agreed format.

### Rotating roles


| Period         | Tech lead (architecture, merges) | Docs and Qadam owner (tasks, README, notes) | QA and CI owner (tests, pipeline, bugs) |
| -------------- | -------------------------------- | ------------------------------------------- | --------------------------------------- |
| Oct - Dec 2026 | Shynggys                         | Mukhammedali                                | Alikhan                                 |
| Jan - Feb 2027 | Mukhammedali                     | Alikhan                                     | Shynggys                                |
| Mar - Apr 2027 | Alikhan                          | Shynggys                                    | Mukhammedali                            |


**Supervisor:** *Kydyrbekova Aigerim Balgabaevna*

## Project management

- **Qadam board:** [Project board](https://qadam.ozimiz.kz/project/ffd2ef95-6598-4e66-973a-cda6251457a0/board)
- **Tracker:** Qadam. The supervisor has approved it as the project tracker. Access for the supervisor and the committee is given on request.
- **Tasks:** one **Qadam** task per piece of work, with a responsible member, expected outcome, acceptance criteria and deadline. A task is closed only when its acceptance criteria are met.
- **Workflow:** create a branch `<TASK-ID>-short-name`, commit with `<TASK-ID>: message`, open a pull request that explains the change, references the task and says how the work was checked, get a review from another member, merge into `main`. Add the link to the pull request in the Qadam task.
- **Milestones:** pre-defense 1 on 24 October 2026 (tag `pre-defense-1`). The dates of later pre-defenses will be added when they are announced.



## Project status


| Stage                                                                                  | Status                                        |
| -------------------------------------------------------------------------------------- | --------------------------------------------- |
| Repository, README, **Qadam** board                                                    | ready for pre-defense 1 (tag `pre-defense-1`) |
| Proposal, evidence of relevance (3 interviews)                                         | ready for pre-defense 1                       |
| Literature review (28 sources), comparison of existing systems (3 apps tested)         | ready for pre-defense 1                       |
| Technology comparison, requirements, architecture and diagrams, verification plan | ready for pre-defense 1                       |
| UX prototype ÖSIM-AI, project management and risks                                     | ready for pre-defense 1                       |
| Supervisor feedback on the key documents                                               | requested from the supervisor |
| Fine-tuned models, ONNX, Grad-CAM, rejection rules                                     | second version; 59% on PlantDoc photos        |
| Backend: accounts, diagnosis, advice, history                                          | first version, tested                         |
| Web application (PWA, kk/ru/en)                                                        | first version, tested                         |
| Knowledge base                                                                         | 63 of 63 diseases, second review not done     |
| Advice by a language model                                                             | implemented, not tried with a real provider   |
| Own field photo set, evaluation of advice by people, security and usability tests      | not started                                   |


*Update this table at every milestone.*

## Data, licences and limitations

- **Datasets:** [PlantVillage](https://github.com/spmohanty/plantvillage-dataset) (images taken in controlled conditions), PlantWild (CC BY-NC-ND 4.0), PlantSeg (CC BY-NC 4.0), PlantDoc, and later our own field photos. The first two allow study use only, so the model must not be used commercially. Check the licence of each dataset before sharing anything. Datasets are not stored in this repository.
- **Crops:** 23 crops, including rice and wheat. Not every disease of a crop is covered. Every disease has at least one cited source, but the summaries and the advice are not yet checked by a second team member or an agronomist. For six diseases (bean halo blight and mosaic, cabbage black rot, lettuce mosaic, wheat leaf streak and loose smut) the sources give no treatment for sick plants, so the advice is mainly prevention.
- **Known limitation:** accuracy on real field photos is much lower than on laboratory photos. This is why the evaluation includes separate field test sets.
- **Advice disclaimer:** the system gives information based on cited sources and can be wrong. It does not replace an agronomist.
- **Privacy:** user photos and accounts are stored only for the history feature. No secrets or personal data are committed to the repository.

