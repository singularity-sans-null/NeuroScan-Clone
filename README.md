
# NeuroScan

**NeuroScan** is an AI-powered Brain Tumor Classification, Explainability, Segmentation, and Report Generation System developed using **PyTorch** and **Streamlit**. It is an end-to-end deep learning application that assists in the analysis of brain Magnetic Resonance Imaging (MRI) scans by combining multiple artificial intelligence techniques into a single interactive platform.

Unlike traditional classification systems that only predict the type of tumor, NeuroScan provides a comprehensive analysis workflow. After an MRI image is uploaded, the application automatically:

- Classifies the MRI into one of four categories:
  - Glioma
  - Meningioma
  - Pituitary Tumor
  - No Tumor
- Predicts the confidence score for each class.
- Generates a **Grad-CAM explainability heatmap** showing the rgfbvorms **pixel-level tumor segmentation** using a U-Net architecture to accurately localize the tumor.
- Produces a colored overlay of the predicted tumor region on the original MRI for easier visualization.
- Calculates useful segmentation statistics, including the estimated tumor area.
- Generates a **professional downloadable PDF report** containing the AI predictions, confidence scores, segmentation results, visual explanations, and medical disclaimer for documentation and review.

The project was developed as an academic prototype to demonstrate the practical application of Deep Learning, Computer Vision, and Explainable Artificial Intelligence (XAI) in medical image analysis. By combining classification, explainability, segmentation, and automated report generation into one application, NeuroScan aims to improve transparency, usability, and interpretability of AI-assisted medical imaging systems.

The system provides an intuitive interface that can be used by students, researchers, educators, and healthcare professionals for educational, research, and demonstration purposes. Although NeuroScan is capable of performing automated MRI analysis, it is intended **solely for research and educational use** and should **not** be used as a substitute for professional clinical diagnosis.

---

## Features

**Analysis**
* Four-class tumor classification (Glioma, Meningioma, Pituitary, No Tumor) with EfficientNet-B0
* Confidence grading (high / moderate / low): close calls, including the glioma-vs-meningioma pair the model confuses most, are flagged for review
* Grad-CAM and Grad-CAM++ explainability, plus a side-by-side explanation for the runner-up class
* U-Net tumor segmentation, cross-checked against the classifier (disagreements are flagged)
* A screen that flags uploads that don't look like a brain MRI before analysis

**Workflows**
* Single patient, batch (one PDF per patient, ZIP with a CSV summary), 3D volumetric and longitudinal comparison modes
* DICOM input: patient details from the header, scanner-position slice ordering, and real spacing for volumes in mL
* Clinician review: confirm or override the finding, adjust or replace the mask, sign off, and export a feedback package (image, masks, review.json) for retraining
* 3D export: tumor and brain surfaces as STL/OBJ, masks and MRI as NIfTI
* Session history to reopen earlier results, and a clear button in every mode

**Reports**
* PDF with patient details, findings, confidence level, class probabilities, the four images, a clinician sign-off block, model and weights versions, and "Page X of Y"

**Engineering**
* All processing happens in memory, so users of a hosted app never share files
* Results are cached by image content, so re-running a scan skips the models
* Unit and end-to-end tests (`pytest`) with GitHub Actions CI

---

## Project Overview

NeuroScan uses two independent deep learning models working together.

### 1. EfficientNet-B0 Classifier

The classifier determines whether an MRI scan belongs to one of four classes:

* Glioma
* Meningioma
* Pituitary Tumor
* No Tumor

The classifier also outputs a confidence score for every prediction.

---

### 2. Grad-CAM Explainability

To improve transparency, NeuroScan generates a Grad-CAM heatmap highlighting the image regions that contributed most to the classification decision.

This enables users to understand **why** the model predicted a particular tumor class instead of treating the neural network as a black box.

---

### 3. U-Net Segmentation

The segmentation model performs pixel-level prediction to identify the exact tumor region.

Unlike the classifier, which predicts only the tumor type, the U-Net predicts whether each pixel belongs to the tumor, producing a binary segmentation mask that localizes the tumor within the MRI image.

---

## System Architecture

```text
                     Brain MRI Image
                            │
                            ▼
                 EfficientNet-B0 Classifier
                            │
          ┌─────────────────┴─────────────────┐
          ▼                                   ▼
   Tumor Classification               Confidence Score
          │
          ▼
     Grad-CAM Heatmap
          │
          ▼
      U-Net Segmentation
          │
          ▼
    Tumor Segmentation Mask
          │
          ▼
     Final Visualization
```

## Video Demo

A video demo is in the assets folder - screenshot:
```text
├── assets/
        ├── screenshots/
        └── demo_video.mkv
```
---

## Disclaimer

NeuroScan is still prototype.
All predictions generated by this application should be reviewed and verified by qualified healthcare professionals.


## 📁 Project Structure

```text
NeuroScan/
│
├── classifier/
│   ├── config.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── gradcam.py
│   ├── model.py
│   ├── train.py
│   └── utils.py
│
├── segmentation/
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── test_model.py
│ 
│
├── streamlit_app/
│   ├── app.py
│   ├── pdf_report.py
│
├── saved_models/
│   ├── best_classifier.pth
│   ├── best_unet.pth
│   └── ...
│
├── dataset/
│   ├── classification/
│   └── Segmentation/
│
├── assets/
│   ├── screenshots/
│   ├── logo.png
│   └── demo/
│
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

# 📂 Directory Description

### `classifier/`

Contains the complete image classification pipeline based on **EfficientNet-B0**.

Files include:

* `config.py` — Model configuration and hyperparameters
* `dataset.py` — Dataset loading and preprocessing
* `model.py` — EfficientNet-B0 architecture
* `train.py` — Classification model training
* `evaluate.py` — Model evaluation
* `gradcam.py` — Grad-CAM explainability
* `utils.py` — Helper functions

---

### `segmentation/`

Contains the complete implementation of the **U-Net** segmentation model.

Files include:

* `config.py` — Segmentation configuration
* `dataset.py` — MRI image and mask loader
* `model.py` — U-Net architecture
* `train.py` — Model training pipeline
* `test_model.py` — Segmentation inference and visualization
* `utils.py` — Utility functions

---

### `streamlit_app/`

Contains the Streamlit web application and professional PDF creation function.

The application integrates:

* MRI image upload
* Tumor classification
* Confidence prediction
* Grad-CAM visualization
* Tumor segmentation
* Final result display
* Printable Professional PDF


---

### `saved_models/`

Stores trained model checkpoints.

Example:

* `best_classifier.pth`
* `best_unet.pth`

These files are automatically loaded by the Streamlit application during inference.
A detailed evaluation of the model can be found in the model_assessment.txt document.

---

### `datasets/`

Contains the datasets used for training.

The repository expects two independent datasets:

* Brain Tumor Classification Dataset
* Brain Tumor Segmentation Dataset

The datasets are not included in this repository due to their size.

---

### `assets/`

Stores media used in the documentation, including:

* Application screenshots
* Project logo
* Demonstration GIFs
* Figures used in the README

---

##  Technologies Used

| Component               | Technology      |
| ----------------------- | --------------- |
| Programming Language    | Python 3.12     |
| Deep Learning Framework | PyTorch         |
| Computer Vision         | OpenCV          |
| Image Processing        | Pillow          |
| Data Augmentation       | Albumentations  |
| Explainability          | Grad-CAM        |
| Segmentation            | U-Net           |
| Classification          | EfficientNet-B0 |
| Frontend                | Streamlit       |
| Numerical Computing     | NumPy           |
| Visualization           | Matplotlib      |
| Progress Monitoring     | tqdm            |
| PDF                     | reportlab       |

# ⚙️ System Requirements

Before running NeuroScan, ensure your system meets the following requirements.

## Minimum Requirements

| Component        | Requirement                                    |
| ---------------- | ---------------------------------------------- |
| Operating System | Windows 10/11, Linux, or macOS                 |
| Python           | Python 3.10 or later (Python 3.12 recommended) |
| RAM              | 8 GB                                           |
| Storage          | At least 5 GB free space                       |
| Processor        | Intel Core i5 (or equivalent)                  |

---

## Recommended Requirements

| Component        | Requirement                  |
| ---------------- | ---------------------------- |
| Operating System | Windows 11 or Ubuntu 22.04   |
| Python           | Python 3.12                  |
| RAM              | 16 GB or higher              |
| GPU              | NVIDIA GPU with CUDA support |
| CUDA             | Version 11.8 or later        |
| VRAM             | 6 GB or more                 |

Although GPU acceleration significantly reduces training time, the application can also run entirely on the CPU.

---

# 🛠 Installation Guide

## Step 1 — Clone the Repository

```bash
git clone https://github.com/singularity-sans-null/NeuroScan.git
```

Move into the project directory.

```bash
cd NeuroScan
```

---

## Step 2 — Create a Virtual Environment

### Windows

```bash
python -m venv venv
```

Activate the environment.

```bash
venv\Scripts\activate
```
if this throws an UnAuthorizedAccess error
```bash
CategoryInfo : SecurityError... 
```

Go to your PowerShell and run:
```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
when prompted type
```bash
Y
```

Then re Activate the environment.
```bash
venv\Scripts\activate
```
---

### Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## Step 3 — Upgrade pip

```bash
python -m pip install --upgrade pip
```

---

## Step 4 — Install Dependencies

Install every required library using the provided requirements file.

```bash
pip install -r requirements.txt
```

Installation may take several minutes depending on your internet connection.

---

# Main Python Libraries

NeuroScan relies on the following major libraries:

* PyTorch
* TorchVision
* Streamlit
* NumPy
* OpenCV
* Pillow
* Albumentations
* Matplotlib
* tqdm
* pytorch-grad-cam
* scikit-learn
* reportlab

Additional supporting libraries are automatically installed through the `requirements.txt` file.

---


# 📂 Downloading the Model Files

The repository expects trained model checkpoints inside the `saved_models` directory.

Example:

```text
saved_models/
│
├── best_classifier.pth
├── best_unet.pth
└── ...
```
# Download Pre-trained Models

The trained model weights are not included in this repository due to GitHub file size limitations.
Automatically download models:
In the project's root directory, run
```bash
python -m utils.download_models
```
or

Download the pretrained checkpoints from the links below and place them inside the `saved_models` directory.

| Model             | Download              |
| ---------------   | --------------------- |
| Pretrained_models | **https://drive.google.com/drive/folders/1Ttthv-biPp2o81KV0p37RcEk1mTor9CM?usp=drive_link** |



After downloading, your project structure should look like:

```text
saved_models/
│
├── best_classifier.pth
├── best_unet.pth
└── ...
```

The Streamlit application automatically loads these checkpoints during inference.

If the files are not found, the application will prompt you to train the models or download the pretrained weights before running.

If the checkpoints are missing, train the models using the instructions provided later in this document before running the application.

---

# 📂 Dataset Setup

The datasets used in this project are **not included** in this repository due to their size and licensing restrictions.

Please download the required datasets from Kaggle using the links below.

## Brain Tumor Classification Dataset

**Kaggle Link:**
**🔗 https://www.kaggle.com/datasets/indk214/brain-tumor-dataset-segmentation-and-classification**

After downloading:

1. Extract the downloaded ZIP file.
2. Copy the extracted **classification** dataset folder.
3. Paste it into the project's `dataset/` directory.

The folder structure should be:

```text
NeuroScan/
│
├── dataset/
│   └── classification/
│       ├── Training/
│       └── Testing/
```

---

## Brain Tumor Segmentation Dataset
4. Copy the extracted **Segmentation** dataset folder.
5. Paste it into the project's `dataset/` directory.

The folder structure should be:

```text
NeuroScan/
│
├── dataset/
│   └── Segmentation/
│           ├── glioma/
│           ├── meningioma/
│           └── pituitary/
```

---

## Final Directory Structure

After downloading and extracting both datasets, your project should look like this:

```text
NeuroScan/
│
├── dataset/
│   ├── classification/
│   │   ├── Training/
│   │   └── Testing/
│   │
│   └── Segmentation/
│           ├── glioma/
│           ├── meningioma/
│           └── pituitary/
```

> **Important:** Simply extract the downloaded datasets and paste them into the `dataset` folder. No additional preprocessing or file renaming is required.


# 📁 About Dataset

NeuroScan uses two independent datasets.

## Classification Dataset

Place the classification dataset inside:

```text
dataset/
└── classification/
    ├── Training/
    │   ├── glioma/
    │   ├── meningioma/
    │   ├── pituitary/
    │   └── notumor/
    │
    │
    └── Testing/
        ├── glioma/
        ├── meningioma/
        ├── pituitary/
        └── notumor/
```

---

## Segmentation Dataset

The segmentation dataset follows a paired-image structure, where each MRI image has a corresponding binary mask with the same filename plus the `_mask` suffix.

Example:

```text
dataset/
└── Segmentation/
        ├── glioma/
        │   ├── enh_1.png
        │   ├── enh_1_mask.png
        │   ├── enh_2.png
        │   ├── enh_2_mask.png
        │   └── ...
        │
        ├── meningioma/
        ├── pituitary/
        └── ...
```

Each mask must satisfy the following conditions:

* Background pixels are black.
* Tumor pixels are white.
* Every MRI image must have exactly one corresponding mask.
* MRI images and masks must have identical filenames except for the `_mask` suffix.

Example:

```text
enh_35.png
enh_35_mask.png
```

---

# Verify Installation

To verify that the installation completed successfully, run:

```bash
python --version
```

Then verify PyTorch:

```bash
python -c "import torch; print(torch.__version__)"
```

Verify Streamlit:

```bash
streamlit --version
```

If all commands execute successfully without errors, NeuroScan has been installed correctly and is ready for training or inference.

## Running the Project

NeuroScan is organized as a Python package. Therefore, Python modules should be executed from the **project root directory** using the `-m` flag instead of running individual files directly.

### Correct

Run modules like this:

```bash
python -m segmentation.train
```

```bash
python -m segmentation.dataset
```

```bash
python -m segmentation.model
```

```bash
python -m classifier.train
```

```bash
python -m classifier.dataset
```

## To launch the Streamlit application:
In the Project root run:

```bash
streamlit run streamlit_app/app.py
```

---

### Incorrect

Avoid running modules directly like this:

```bash
python segmentation/train.py
```

```bash
python segmentation/dataset.py
```

```bash
python classifier/train.py
```

Running modules directly may result in import errors such as:

```
ModuleNotFoundError: No module named 'segmentation'
```

or

```
ModuleNotFoundError: No module named 'classifier'
```

because the project uses package-based imports.

Always execute modules using the `python -m` syntax from the project root.

---

## Running the tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

The model tests run when the weights are in `saved_models/`, or when
`NEUROSCAN_MODEL_TESTS=1` is set (which downloads them from the Hugging Face Hub).
