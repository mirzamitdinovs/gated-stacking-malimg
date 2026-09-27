# Gated Stacking for Malware Image Classification (Malimg)

An ensemble pipeline for 25-class malware image classification on the Malimg dataset. Combines EfficientNet-B0, a compact custom CNN (~0.25M parameters), and a class-specific specialist model through MLP stacking with an argmax gate override.

<!-- TODO(sayyod): add paper link once published -->

## Method

1. **EfficientNet-B0** -- pretrained on ImageNet, fine-tuned on Malimg (40 epochs, AdamW, cosine LR schedule).
2. **CustomCNN-0.25M** -- a lightweight 4-block CNN (16 > 32 > 64 > 96 channels with BatchNorm, ReLU, pooling) followed by a 2-layer classifier. Trained from scratch (50 epochs).
3. **C2LOP.P specialist** -- an EfficientNet-B0 variant trained with limited examples per class and BCE loss on the target logit, focusing on the hardest class. Trained for 50 epochs.
4. **MLP stacking** -- an MLP fusion head takes concatenated logits from EfficientNet-B0 and CustomCNN as input (50-dim) and outputs 25-class predictions (20 epochs). An argmax override substitutes the specialist's prediction when it predicts C2LOP.P.

## Dataset

The Malimg dataset contains grayscale images of malware binaries visualized as images, covering 25 malware families. The dataset originates from: L. Nataraj, S. Karthikeyan, G. Jacob, and B. S. Manjunath, "Malware Images: Visualization and Automatic Classification," VizSec 2011.

Expected layout:

```
malimg_dataset/
  train/
    Adialer.C/
    Agent.FYI/
    ...
  val/
    Adialer.C/
    Agent.FYI/
    ...
```

## Setup

```bash
pip install -r requirements.txt
```

## Training

Run the full pipeline sequentially:

```bash
python src/train_effb0.py --config configs/default.yaml --pretrained
python src/train_custom_cnn.py --config configs/default.yaml
python src/train_specialist.py --config configs/default.yaml --pretrained
python src/train_mlp.py --config configs/default.yaml
```

Or evaluate the ensemble:

```bash
python src/eval_ensemble.py --config configs/default.yaml
```

On Windows, run everything at once:

```powershell
scripts\run_all.ps1
```

### Key hyperparameters (from `configs/default.yaml`)

| Parameter | Value |
|---|---|
| Image size | 224 x 224 |
| Batch size | 32 |
| EfficientNet-B0 LR | 5e-4 |
| Custom CNN LR | 1e-3 |
| Specialist LR | 5e-4 |
| MLP hidden dim | 256 |
| MLP dropout | 0.2 |
| AMP | enabled |

## Results

<!-- TODO(sayyod): fill in accuracy, precision, recall, F1 from your best run -->

| Model | Accuracy | F1 (macro) |
|---|---|---|
| EfficientNet-B0 | <!-- TODO --> | <!-- TODO --> |
| CustomCNN-0.25M | <!-- TODO --> | <!-- TODO --> |
| MLP stacking | <!-- TODO --> | <!-- TODO --> |
| Gated ensemble | <!-- TODO --> | <!-- TODO --> |

## Outputs

- `checkpoints/` -- best model weights for each component
- `outputs/` -- metrics CSVs, training curves, confusion matrices

## Project structure

```
configs/
  default.yaml          -- all hyperparameters
src/
  models.py             -- CustomCNN025M, EfficientNet-B0 builder, MLPFusion
  data.py               -- dataset loading and augmentation
  train_effb0.py        -- EfficientNet-B0 training
  train_custom_cnn.py   -- custom CNN training
  train_specialist.py   -- C2LOP.P specialist training
  train_mlp.py          -- MLP stacking head training
  eval_ensemble.py      -- gated ensemble evaluation
  metrics.py            -- evaluation metrics
  plot_curves.py        -- training curve visualization
  plotting.py           -- confusion matrix plotting
  train_utils.py        -- shared training utilities
  utils.py              -- general helpers
```

## Citation

<!-- TODO(sayyod): add BibTeX citation once the paper is published -->

## License

<!-- TODO(sayyod): add license -->
