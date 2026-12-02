# AGENTS.md

Real-time vehicle detection/counting: Ultralytics YOLO (fine-tuned on VisDrone) with ByteTrack, via `ultralytics.solutions.ObjectCounter`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt   # ultralytics + opencv-python (unpinned)
```

`training/model.pt` is required but untracked. README says to download it from the GitHub release page; a local copy may already exist.

## Running the counter

- Run from `src/`, not the repo root — the model path is relative: `cd src && python main.py`
- Replace the `path/to/input.mp4` and `path/to/output.mp4` placeholders in `src/main.py` before running.
- `show=True` opens a window, so this needs a display; headless environments must change it.
- The counting line hardcodes `x=1080` in `region_points`; adjust for other frame widths.
- `ultralytics.checks()` runs at import and prints environment diagnostics.

## Training

- Entrypoint is `training/training.ipynb`; cells are order-dependent (install, `model.train(data="VisDrone.yaml", epochs=25, imgsz=768)`, `plot_results`).
- All notebook paths are relative to `training/` (`./model.pt`, `VisDrone.yaml`, `./results.csv`).
- `training/VisDrone.yaml` downloads and converts the VisDrone2019-DET dataset (~2.3 GB) on first training run; needs network and ideally a GPU.
- `training/results.csv` is the tracked 100-epoch training log, not generated test output.

## Repo quirks

- No tests, lint, typecheck, CI, or package config. Verify changes by running the script or notebook.
- `.gitignore` ignores almost everything (`*.*` plus narrow exceptions). Only `.py`, `.ipynb`, `.csv`, `.yaml`, `.gitignore`, `requirements.txt`, `README.md`, and `AGENTS.md` can be committed — add an exception for any new file type or it will silently stay untracked.
- `external/` is ignored scratch space; weights, videos, and images are untracked by design.
