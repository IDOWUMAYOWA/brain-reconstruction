# MRI Image Inpainting with Deep Learning

This project implements and compares deep learning models for reconstructing missing regions in MRI brain images.  
It follows an **assessment-faithful, reproducible, and well-structured pipeline** using PyTorch.

The project focuses on **MRI image inpainting**, where parts of an image are missing and must be recovered using learned spatial context.

---

## Problem Description

MRI scans can contain missing or corrupted regions due to acquisition artifacts.  
The objective of this project is to **reconstruct the missing regions** using neural networks trained on synthetically corrupted MRI images.

The provided test set contains **only corrupted images** and does **not include ground truth**, which directly influences the training and evaluation design.

---

## Key Design Choice (Important)

Because the test set does not include clean targets:

- A **binary corruption mask** is extracted directly from the provided corrupted test images
- This mask is applied to clean synthetic MRI images during training
- This ensures that the **training corruption pattern exactly matches the test data**

This approach avoids arbitrary assumptions (e.g. fixed mask ratios) and ensures realistic generalization.

---

## Project Structure
mri-image-inpainting/
├── data/
│   ├── raw/
│   │   └── test_set.npy
│   └── processed/
│       └── training_data.npy
│
├── models/
│   ├── unet.py
│   └── autoencoder.py
│
├── pipeline/
│   ├── dataset.py
│   ├── train.py
│   └── inference.py
│
├── configs/
│   └── config.yaml
│
├── test.ipynb
│
├── checkpoints/
│   ├── unet.pth
│   └── autoencoder.pth
│
│
├── requirements.txt
└── README.md

## Training & Validation Visualization (test.ipynb Notebook)

During training, both **training** and **validation loss** are plotted live inside the notebook using a **Jupyter-safe plotting method**.

This allows:

- Monitoring model convergence
- Detecting overfitting
- Matching the assessment’s expected workflow

---

## Evaluation Metrics

Quantitative evaluation is performed **only on the validation set**, where clean ground truth is available.

### Metrics Used

- **L1 Loss (↓)** – pixel-wise reconstruction error  
- **PSNR (↑)** – signal fidelity  
- **SSIM (↑)** – structural similarity  

Metrics are **not computed on the test set**, since ground truth is unavailable.

---

## Results

### Validation Set Performance

| Model         | L1 Loss ↓ | PSNR ↑ (dB) | SSIM ↑ |
|--------------|-----------|-------------|--------|
| **U-Net**     | **0.0202** | **30.06**   | **0.8798** |
| Autoencoder  | 0.0306    | 26.68       | 0.7626 |

The U-Net consistently outperforms the autoencoder across all metrics, confirming the importance of **skip connections** for preserving spatial structure in MRI image inpainting.
