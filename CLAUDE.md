# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Language

**所有对话和解释请使用中文回复。** 代码注释、变量命名等保持英文不变。

## Commands

```bash
# Install in development mode
pip install -e .

# Run all tests (fast tests only)
pytest tests/

# Run a single test
pytest tests/test_python.py::test_model_forward -xvs

# Run slow tests (opt-in with --slow flag)
pytest tests/ --slow -xvs

# Run tests for a specific test file
pytest tests/test_exports.py -xvs

# Linting & formatting
ruff check .              # lint
yapf -i <file>.py         # format (configured in pyproject.toml)
codespell                 # spell check
```

## CLI Usage

The `yolo` CLI follows: `yolo TASK MODE ARGS`

```bash
yolo detect train data=coco8.yaml model=yolo11n.pt epochs=100
yolo predict model=yolo11n.pt source='https://ultralytics.com/images/bus.jpg'
yolo val model=yolo11n.pt data=coco8.yaml
yolo export model=yolo11n.pt format=onnx
```

Special commands: `yolo help`, `yolo checks`, `yolo settings`, `yolo cfg`

## Architecture

### Top-level structure

```
ultralytics/
├── cfg/              # CLI entrypoint, config, task/mode/CLI definitions
├── data/             # Dataset loading, augmentation, annotation, splitting
├── engine/           # Core framework: Model, Trainer, Predictor, Validator, Exporter, Tuner
├── hub/              # Ultralytics HUB integration (auth, session, utils)
├── models/           # Task-specific model implementations
│   ├── yolo/         #   detect/, segment/, classify/, pose/, obb/, world/, yoloe/
│   ├── sam/          #   SAM model + modules/
│   ├── fastsam/      #   FastSAM
│   ├── nas/          #   Neural Architecture Search
│   └── rtdetr/       #   RT-DETR
├── nn/               # Neural network building blocks
│   ├── modules/      #   conv.py, block.py, head.py, transformer.py, activation.py
│   ├── tasks.py      #   Model classes (BaseModel, DetectionModel, etc.) + parse_model
│   └── autobackend.py # Auto backend selection (PyTorch, ONNX, TensorRT, etc.)
├── solutions/        # Application-level solutions (counting, heatmaps, blur, etc.)
├── trackers/         # Object tracking (BoT-SORT, ByteTrack)
└── utils/            # metrics, ops, plotting, torch_utils, checks, downloads, etc.
```

### Key patterns

1. **Model hierarchy**: `engine/model.py` → `Model` (base) → `models/yolo/model.py` → `YOLO`. Each model type (SAM, RTDETR, etc.) follows the same pattern.

2. **Task-specific dispatch**: Each task folder under `models/yolo/` has `predict.py`, `train.py`, `val.py`. At runtime, `model.task_map` maps the task string to the correct Trainer/Predictor/Validator classes.

3. **YAML-defined architecture**: Models are defined in YAML config files (e.g., `yolo11n.yaml`). `nn/tasks.py:parse_model()` builds the PyTorch module from the YAML description by looking up module names in the `nn/modules/` registry.

4. **Engine modes**: The 6 core modes (`train`, `val`, `predict`, `export`, `track`, `benchmark`) each have a dedicated base class in `engine/`. Custom behavior goes in the task-specific subclass.

5. **Configuration**: All defaults in `cfg/default.yaml`. Runtime overrides via CLI args or Python kwargs, merged by `cfg/__init__.py:get_cfg()`.

6. **Callback system**: Plugins can hook into training/prediction lifecycle via `callbacks/`. HUB, W&B, Comet, TensorBoard, and MLflow integrations use this.

7. **Exporter pipeline** (`engine/exporter.py`): Model → ONNX → TensorRT → CoreML → OpenVINO → TF → TF.js → Paddle → TFLite → Edge TPU → NCNN → RKNN.

## Important files

| File | Purpose |
|------|---------|
| `pyproject.toml` | Build config, dependencies, tool settings |
| `ultralytics/__init__.py` | Public API exports (YOLO, SAM, etc.) |
| `ultralytics/cfg/__init__.py` | CLI entrypoint, TASK2DATA/TASK2MODEL maps |
| `ultralytics/cfg/default.yaml` | All hyperparameter defaults |
| `ultralytics/engine/model.py` | Base Model class (train/val/predict/export/track API) |
| `ultralytics/engine/trainer.py` | BaseTrainer |
| `ultralytics/engine/predictor.py` | BasePredictor |
| `ultralytics/engine/exporter.py` | Export pipeline |
| `ultralytics/nn/tasks.py` | PyTorch model classes, parse_model(), weight loading |
| `ultralytics/nn/autobackend.py` | Inference backend abstraction |
| `ultralytics/nn/modules/` | All neural network layer implementations |
| `ultralytics/models/yolo/model.py` | YOLO class (main user-facing model) |
| `tests/conftest.py` | Pytest fixtures, constants, session setup/teardown |
| `tests/__init__.py` | Test constants (MODEL, SOURCE, TASK_MODEL_DATA) |
