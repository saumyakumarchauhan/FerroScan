<div align="center">

# 🔩 FerroScan

### Pixel-level steel surface defect segmentation

**A CLAHE-enhanced, calibrated U-Net++ × FPN ensemble that finds and outlines four classes of surface defects on rolled steel strips.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![SMP](https://img.shields.io/badge/segmentation--models--pytorch-0.3+-8A2BE2)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?logo=opencv&logoColor=white)
![W&B](https://img.shields.io/badge/Weights_&_Biases-tracked-FFBE00?logo=weightsandbiases&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit&logoColor=white)

**Test score: `0.697`** &nbsp;·&nbsp; **Validation score: `0.621`** &nbsp;·&nbsp; **~3.9× higher foreground Dice than the from-scratch baseline**

</div>

---

## 🎯 The problem

On a steel production line, a scratch, pit or inclusion that is only a few pixels wide can make a whole coil fail inspection. Checking by eye is slow and inconsistent. FerroScan looks at each `128 × 800` grayscale strip image and returns a **separate pixel mask for each of four defect classes** (`defect_a`, `defect_b`, `defect_c`, `defect_d`). One image can contain several defect types at once, so this is **multi-label semantic segmentation**.

The task is hard in three ways:

- **Most images have no defect at all.** A model can score well just by predicting "clean" everywhere, so false positives on empty images have to be kept down on purpose.
- **The classes are very imbalanced.** Some defect types and combinations of types are rare.
- **The defects are low-contrast and thin.** Many are faint textures against a noisy metal surface.

## ⚙️ Pipeline

```mermaid
flowchart LR
    A[Grayscale strip<br/>128×800] --> B[3-channel feature stack]
    B --> B1[Ch1: raw gray]
    B --> B2[Ch2: CLAHE 8×8]
    B --> B3[Ch3: CLAHE 4×16 + Sobel]
    B1 & B2 & B3 --> C{Ensemble}
    C --> D[U-Net++ · EffNet-B3 · SCSE<br/>weight 0.60]
    C --> E[FPN · EffNet-B3<br/>weight 0.40]
    D & E --> F[4-view TTA]
    F --> G[Per-class calibration<br/>threshold · peak · min-area]
    G --> H[Morphological refinement]
    H --> I[4 defect masks<br/>RLE encoded]
```

## ✨ What makes it work

| | Technique | Why it matters |
|---|---|---|
| 🧪 | **3-channel feature engineering**: raw grayscale, isotropic CLAHE `8×8`, and anisotropic CLAHE `4×16` blended with Sobel gradient magnitude | Turns one flat grayscale channel into three views that bring out faint scratches and edges, and still fits ImageNet-pretrained encoders |
| ⚖️ | **Multi-label stratified `85/15` split** on defect combinations, plus a **bounded square-root `WeightedRandomSampler`** | Rare defect combinations appear in both splits, and the model sees them more often without overfitting to them |
| 🎯 | **Hybrid loss**: Focal BCE (`0.32`) + asymmetric Tversky (`0.35`) + foreground Dice (`0.25`) + empty-channel false-positive penalty (`0.08`) | Each term targets a different failure: hard pixels, missed defects, mask overlap, and false alarms on clean images |
| 🧠 | **Two pretrained architectures**: U-Net++ with SCSE attention and FPN, both on EfficientNet-B3 | U-Net++ gives sharp boundaries, FPN handles defects at different scales. They make different mistakes, which is what makes an ensemble useful |
| 🔁 | **4-view test-time augmentation** (original, horizontal flip, vertical flip, both) | More stable predictions at no training cost |
| 🎛️ | **Per-class calibration** of pixel threshold, peak-confidence gate and minimum area, then consensus pruning and morphological cleanup | Removes small noisy blobs and empty-image false positives. This step raised the test score from `0.621` to `0.697` |
| 📈 | **Experiment tracking** with Weights & Biases | Logs loss curves, metrics and GPU usage for every run |

## 📊 Results

Validation split (15%, stratified):

| Model | Backbone | Mean FG Dice | Empty-mask accuracy | Score |
| :--- | :--- | :---: | :---: | :---: |
| U-Net (baseline) | trained from scratch | 0.1259 | 0.2480 | 0.2426 |
| U-Net++ + SCSE attention | EfficientNet-B3 | 0.3950 | 0.6965 | 0.5449 |
| FPN | EfficientNet-B3 | 0.4833 | **0.8190** | 0.6198 |
| **🏆 Calibrated ensemble** | **U-Net++ (0.60) + FPN (0.40)** | **0.4864** | 0.8093 | **0.6209** |

> **Hidden test set: `0.69734`**, after consensus pruning and morphological refinement.

The from-scratch U-Net is kept in the table as a reference point: pretrained encoders plus the feature stack give **~3.9× higher foreground Dice** than it.

## 🗂️ Repository layout

```
FerroScan/
├── notebooks/
│   ├── 01_eda.ipynb              # data exploration, class imbalance, RLE checks
│   ├── 02_baseline.ipynb         # baseline training run
│   └── 03_full_pipeline.ipynb    # full training, ensemble calibration, error analysis
├── src/
│   ├── datasets.py               # RLE encode/decode, 3-channel loader, dataset, augmentations
│   ├── models.py                 # scratch U-Net + U-Net++ / FPN factory
│   ├── losses.py                 # hybrid Focal + Tversky + Dice + FP-penalty loss
│   ├── optimization.py           # bounded √-weighted sampler, AdamW + cosine annealing, AMP scaler
│   ├── train_baseline.py         # baseline training loop
│   ├── train_final.py            # trains and evaluates all three models
│   └── inference.py              # 4-view TTA + calibrated ensemble → RLE submission
├── Report.pdf                    # full technical write-up
└── requirements.txt
```

## 🚀 Quick start

```bash
git clone https://github.com/saumyakumarchauhan/FerroScan.git
cd FerroScan
pip install -r requirements.txt
```

Put the data next to the repo like this:

```
data/
├── train.csv        # image_id, defect_type, mask_rle
└── train/           # <image_id>.jpg
```

Train all three models. Each checkpoint is saved with its best validation score:

```bash
cd src
python train_final.py
```

To run the calibrated ensemble on new images, call `run_ensemble_inference(...)` from `src/inference.py` with the two checkpoint paths. It writes RLE-encoded masks to a CSV.

## 🛠️ Tech stack

**PyTorch** · **segmentation-models-pytorch** · **Albumentations** · **OpenCV** · **scikit-learn** · **NumPy / pandas** · **Weights & Biases** · **Streamlit**

## 📄 Technical report

[`Report.pdf`](Report.pdf) covers the details: exploratory analysis, design of the loss and sampler, ablations, calibration and error analysis.

---

<div align="center">

Built by **[Saumya Chauhan](https://github.com/saumyakumarchauhan)** · if this helped you, consider leaving a ⭐

</div>
