# Contrastive Self-Supervised Learning for Chest X-Ray Pneumonia Detection using SimCLR

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)
![SimCLR](https://img.shields.io/badge/Method-SimCLR-green)
![Medical AI](https://img.shields.io/badge/Domain-Medical%20Imaging-red)

## 📌 Project Overview

This project implements **SimCLR (A Simple Framework for Contrastive Learning of Visual Representations)** to detect Pneumonia from Chest X-Ray images. Unlike traditional supervised learning methods that require large amounts of labeled data, this project utilizes **Self-Supervised Learning (SSL)** to extract robust feature representations from unlabeled medical images.

The core objective is to demonstrate how contrastive learning can achieve high performance and data efficiency in medical imaging, a domain where high-quality annotations are often scarce and expensive.

## 🚀 Key Features & Highlights

* **Self-Supervised Pre-training:** Implements the SimCLR framework to learn visual representations without using class labels during the initial training phase.
* **Contrastive Loss (NT-Xent):** Utilizes the Normalized Temperature-scaled Cross Entropy loss to maximize agreement between differently augmented views of the same image.
* **Encoder Architecture:** Uses a **ResNet-18** backbone to balance computational efficiency with feature extraction power.
* **Linear Probe Evaluation:** Assessing the quality of learned features by freezing the encoder and training a simple linear classifier on top.
* **Data Efficiency Analysis:** Evaluates model performance across different fractions of labeled data (10%, 30%, 100%) to demonstrate the effectiveness of SSL in low-data regimes.

## 📊 Performance Metrics

The model was evaluated using a linear probe on the test set, achieving the following metrics:

| Metric | Score |
| :--- | :--- |
| **AUC (Area Under Curve)** | **0.9591** |
| **Accuracy** | **85.90%** |
| **F1-Score** | **0.8967** |
| **Recall (Sensitivity)** | **97.95%** |
| **Precision** | **82.68%** |

> *Note: The high recall (97.95%) indicates the model is exceptionally good at identifying positive Pneumonia cases, which is critical in medical diagnostics to minimize false negatives.*

## 📂 Dataset

The project utilizes the **Chest X-Ray Images (Pneumonia)** dataset available on Kaggle.

* **Source:** [Kaggle Chest X-Ray Images](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)
* **Classes:** Normal vs. Pneumonia
* **Structure:**
    * `train`: Used for self-supervised pre-training and linear probe training.
    * `val`: Used for hyperparameter tuning.
    * `test`: Used for final evaluation.

## 🛠️ Methodology

### 1. Data Augmentation Pipeline
SimCLR relies heavily on strong data augmentation to define positive pairs. The following transformations were applied:
* Random Resized Crops
* Horizontal Flips
* Color Jitter (Brightness, Contrast, Saturation, Hue)
* Gaussian Blur
* Grayscale conversion

### 2. SimCLR Architecture
* **Base Encoder $f(x)$:** ResNet-18 maps augmented images to a representation vector $h$.
* **Projection Head $g(h)$:** A Multi-Layer Perceptron (MLP) maps representations to a latent space $z$ where the contrastive loss is applied.
* **Loss Function:** NT-Xent loss minimizes the distance between positive pairs (augmentations of the same image) while maximizing the distance between negative pairs (other images in the batch).

### 3. Fine-Tuning (Linear Evaluation)
After pre-training, the projection head is discarded. The ResNet-18 encoder weights are frozen, and a linear classifier is trained on top using the labeled dataset to evaluate the quality of the learned features.

## 💻 Installation & Usage

### Requirements
* Python 3.8+
* PyTorch
* Torchvision
* Scikit-learn
* Matplotlib & Seaborn
* NumPy & Pandas

### Running the Notebook
1.  Clone the repository.
2.  Download the dataset from Kaggle and place it in the `input/` directory (or update the path in the notebook).
3.  Run the Jupyter Notebook `simclr.ipynb`.

```bash
# Example training command inside notebook
model = train_simclr(model, loader, optimizer, epochs=20, temperature=0.2)