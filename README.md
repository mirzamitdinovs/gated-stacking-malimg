# Malimg Paper Code

This project contains the full training pipeline for the proposed method used in the Malimg malware image classification paper.

## Folder Structure
```
malimg_paper_code/
  configs/
    default.yaml
  src/
    data.py
    models.py
    metrics.py
    utils.py
    train_utils.py
    train_effb0.py
    train_custom_cnn.py
    train_specialist.py
    train_mlp.py
    eval_ensemble.py
    plot_curves.py
  scripts/
    run_all.ps1
  requirements.txt
  README.md
```

## Dataset Layout
Expected dataset structure:
```
malimg_dataset/
  train/
    class_1/
    class_2/
    ...
  val/
    class_1/
    class_2/
    ...
```

## Quick Start
```bash
pip install -r requirements.txt
python src/train_effb0.py --config configs/default.yaml --pretrained
python src/train_custom_cnn.py --config configs/default.yaml
python src/train_specialist.py --config configs/default.yaml --pretrained
python src/train_mlp.py --config configs/default.yaml
python src/eval_ensemble.py --config configs/default.yaml
```

Or run everything:
```powershell
scripts\run_all.ps1
```

## Outputs
- `checkpoints/` for best models
- `outputs/` for metrics CSVs, curves, confusion matrices

## Notes
- The specialist model focuses on the `C2LOP.P` class.
- The ensemble uses MLP stacking of EfficientNet-B0 + Custom CNN and an argmax override when the specialist predicts C2LOP.P.
