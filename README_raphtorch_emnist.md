# raphtorch-emnist — by Raph

A neat, code‑first **PyTorch** project that teaches a small CNN to read **EMNIST (Balanced)** handwriting — 47 classes of digits + letters, a bit messy, very real. Built to be run from the terminal, shown off on GitHub, and easy to tweak when you fancy a deeper model.

> I like turning messy data into something that makes sense. This repo does that for handwriting. — Raph

## Why this exists
- I wanted a **no‑notebook**, **no‑frills** training loop that still looks professional on GitHub.
- EMNIST is tougher than MNIST (letters! confusion! drama!), which makes it a better flex.
- Everything is small, readable, and ready to extend — swap the CNN, change the schedule, or bolt on a Streamlit demo.

## What’s inside
- Plain **PyTorch** training loop (AdamW + OneCycleLR)
- Character‑friendly augmentation (affine + perspective)
- Optional **AMP**, **Mixup**, **Label Smoothing**
- Reproducible seeds and tidy checkpoints (`best.pt`, `last.pt`)
- Evaluation prints a full report and saves a **confusion matrix** image
- Minimal, modular files you can actually read

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install torch torchvision torchaudio tqdm numpy matplotlib scikit-learn pillow

python3 train.py --epochs 10 --batch-size 128 --lr 3e-4 --mixup --label-smoothing 0.05
python3 eval.py --ckpt checkpoints/best.pt
python3 predict.py --ckpt checkpoints/best.pt --image path/to/your_char.png
```

## CLI at a glance
`train.py`
- `--epochs`, `--batch-size`, `--lr`, `--weight-decay`
- `--val-split`, `--seed`
- `--amp` (mixed precision), `--mixup`, `--mixup-alpha`, `--label-smoothing`
- `--no-augment` to keep things plain

`eval.py`
- `--ckpt` path to a checkpoint
- `--split` `val` or `test`

`predict.py`
- `--ckpt` and `--image` (28×28‑ish grayscale works best)

## Project structure
```
.
├── data.py
├── train.py
├── eval.py
├── predict.py
└── models/
    └── cnn.py
```

## Results (typical)
On EMNIST Balanced, this compact model usually hits **~88–92%** after ~20–30 epochs (seed/hardware dependent). If you’re after a bigger number, train longer, keep augmentation on, and try **--amp**.

The eval script drops **`confusion_matrix.png`** so you can see what letters the model keeps mixing up (hi there, `O` vs `0`).

## Make it yours
- Swap in a tiny ResNet in `models/` and compare.
- Add a Streamlit front‑end for drag‑and‑drop predictions.
- Export to ONNX/TorchScript if you want to deploy.

## Little FAQ
**Why EMNIST, not MNIST?**  
Letters are harder; the signal is better.

**Why no notebooks?**  
CLI > copy‑pasta. Easier to version, test, and share.

## Licence
MIT. Fork freely, remix kindly, credit appreciated.

Made with Python, coffee, and a slight tilt towards British spelling.
