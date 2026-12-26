# Models: data, training, export

Datasets and weights are **not** in Git (NFR-16). `ml/poc/` is the proof of concept from PA2 and is kept as evidence; `ml/training/` is the current code.

| File | What it does |
|---|---|
| `training/download.py` | Downloads PlantVillage (colour and background-free), PlantDoc, Imagenette and ImageNet weights |
| `training/wild.py` | Prepares PlantWild and PlantSeg: class list, small copies, removal of repeated photos, split |
| `training/data.py` | Split by leaf, new backgrounds, augmentation |
| `training/train.py` | Fine-tunes one backbone, chooses epoch, temperature and threshold on validation data, reports lab, field and PlantDoc results |
| `training/export.py` | Writes `models/classifier.*` for the backend, checks ONNX against PyTorch, measures CPU time |
| `training/quality.py` | Share of rejected not-a-leaf, blurred and dark photos |
| `training/crop_choice.py` | What changes when the user names the crop (ADR-007) |
| `training/evaluation.ipynb` | Tables and plots from `training/results/` |

## Run

With Docker and an NVIDIA GPU, from the repository root (Bash; in PowerShell use `${PWD}` and one line):

```bash
docker build -t pda-ml -f ml/Dockerfile .
RUN="docker run --rm --gpus all --shm-size 4g -v pda-data:/data -v $PWD:/work pda-ml"
$RUN python -m ml.training.download --data /data
# Download plantwild.zip and plantseg.zip by hand (links and licences below) into data/zips/
$RUN python -m ml.training.wild --data /data --zips data/zips
$RUN python -m ml.training.train --data /data --model efficientnet_b0     # also resnet50, mobilenetv3_large
$RUN python -m ml.training.export --data /data --model efficientnet_b0
$RUN python -m ml.training.quality --data /data
```

Without a GPU remove `--gpus all` (much slower), or open the repository in Google Colab: `pip install -r ml/requirements.txt` and the same `python -m` commands. `--wandb` logs the run to Weights & Biases: offline by default, online with `WANDB_MODE=online` and `WANDB_API_KEY`.

After `export`, restart the backend: `docker compose restart backend`.

## Give the model to the team

`models/classifier.onnx`, `classifier.pt` and `classifier.json` belong together. Attach them to a GitHub Release; the others put them into `models/`.

## Data

| Data | Used for | Licence note |
|---|---|---|
| [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) | training, validation, lab test | see the repository; to be confirmed (DR-12) |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | field test **only** | CC BY 4.0 |
| [PlantWild](https://huggingface.co/datasets/uqtwei2/PlantWild) | training, validation, field test | **CC BY-NC-ND 4.0**: study use only, photos must not be published |
| [PlantSeg](https://zenodo.org/records/17719108) | training, validation, field test | **CC BY-NC 4.0**: non-commercial use only |
| [Imagenette](https://github.com/fastai/imagenette) | backgrounds, "not a leaf" examples | subset of ImageNet, research use |
