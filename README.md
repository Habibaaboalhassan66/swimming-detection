# 🏊 SwimFed — Privacy-Preserving Swimming Injury Risk Detection

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-YOLOv11-blue)
![Federated Learning](https://img.shields.io/badge/Federated%20Learning-FedAvg-green)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-1D%20CNN-orange)
![Research](https://img.shields.io/badge/Research-Proof%20of%20Concept-purple)
![Grade](https://img.shields.io/badge/Thesis%20Grade-A%2B-success)

## 📌 Project Overview

**SwimFed** is an AI-powered, privacy-preserving framework designed to identify swimming movement patterns associated with elevated injury risk through computer vision, biomechanical analysis, and federated learning.

The system analyzes front-view breaststroke and butterfly swimming videos, extracts upper-body biomechanical features, and flags potentially risky movement patterns for coaches to review. Federated learning enables collaborative model training without centralizing raw athlete videos.

Developed as a graduation thesis at the **German University in Cairo (GUC)**, this research received an **A+**.

**Thesis title:** Learning What Matters: The Evolution of Feature Learning in Federated Systems

## 🎯 Motivation

Competitive swimmers are exposed to repetitive biomechanical loading that can contribute to overuse injuries. Continuous movement assessment is challenging because it requires substantial time and expert observation.

Having been a competitive swimmer for nearly ten years before an injury forced me to stop, I developed SwimFed to explore how AI could assist coaches in identifying potentially risky movement patterns while preserving athlete data privacy.

## ✨ Key Contributions

- Designed and implemented an end-to-end swimming video analysis pipeline.
- Created a custom dataset of 20 real-world swimming videos and manually annotated over 400 frames.
- Fine-tuned stroke-specific YOLOv11 keypoint detection models using Roboflow.
- Developed a biomechanical feature extraction pipeline producing 53 features per frame.
- Implemented a threshold-based risk labeling mechanism.
- Developed a federated 1D-CNN classifier using swimmer-level clients and FedAvg aggregation.
- Investigated hierarchical federated learning and synthetic-to-real transfer using SwimXYZ.
- Evaluated model performance and practical limitations under challenging swimming environments.

## ⚙️ System Architecture

```mermaid
flowchart TD
    A[Swimming Video] --> B[Video Preprocessing]
    B --> C[Stroke Identification]
    C --> D{Swimming Stroke}
    D -->|Breaststroke| E[Breaststroke YOLOv11 Model]
    D -->|Butterfly| F[Butterfly YOLOv11 Model]
    E --> G[Upper-Body Keypoint Detection]
    F --> G
    G --> H[Biomechanical Feature Extraction]
    H --> I[Phase 1: Rule-Based Risk Labeling]
    I --> J[Phase 2: Federated Learning]
    J --> K[Safe or Risky Pattern Classification]
    K --> L[Coach Review]
```

### 1. Video Preprocessing

Swimming videos are processed to improve visual quality and reduce environmental interference through frame extraction, video stabilization, contrast normalization, glare reduction, and shadow correction.

### 2. Stroke Identification

A Roboflow-based workflow identifies whether the swimmer is performing breaststroke or butterfly, enabling the selection of the appropriate stroke-specific keypoint detection model.

### 3. Keypoint Detection

Fine-tuned YOLOv11 models detect seven upper-body landmarks:

- Head
- Left and right shoulders
- Left and right elbows
- Left and right wrists

### 4. Biomechanical Feature Extraction

The detected landmarks are used to construct 53 per-frame features, including joint angles, shoulder asymmetry, shoulder alignment, trunk inclination, elbow angle differences, upper-arm orientations, and wrist position differences.

### 5. Phase 1 — Rule-Based Risk Labeling

Biomechanical features are evaluated against predefined thresholds to assign low-, medium-, or high-risk movement labels. For the high-risk-only binary classification configuration, high-risk frames are mapped to the risky class, while low- and medium-risk frames are mapped to the safe class.

### 6. Phase 2 — Federated Learning

A 1D Convolutional Neural Network learns temporal patterns from sequences of left and right shoulder and elbow angles. Individual swimmers are represented as federated clients. Models are trained locally, and model updates are aggregated using sample-weighted Federated Averaging (FedAvg).

```mermaid
flowchart TD
    S[Global 1D-CNN Model] --> A[Swimmer Client 1]
    S --> B[Swimmer Client 2]
    S --> C[Swimmer Client N]
    A --> D[Local Model Updates]
    B --> D
    C --> D
    D --> E[Weighted FedAvg Aggregation]
    E --> S
```

## 📂 Custom Dataset

Due to the lack of a suitable annotated real-world dataset for the intended task, a custom swimming dataset was developed.

| Dataset characteristic | Description |
|---|---|
| Real-world swimming videos | 20 |
| Manually annotated frames | 400+ |
| Swimming strokes | Breaststroke and butterfly |
| Camera perspective | Front view |
| Upper-body keypoints | 7 |
| Extracted features per frame | 53 |
| Annotation platform | Roboflow |

## 📊 Experimental Results

### Stroke-Specific Keypoint Detection

| Stroke | Precision | Recall | F1-score | mAP@50 |
|---|---:|---:|---:|---:|
| Breaststroke | 94.1% | 100.0% | 97.0% | 99.0% |
| Butterfly | 92.5% | 99.3% | 95.8% | 98.7% |

### Federated Risk Classification

One federated learning experiment included 217 temporal sequences distributed across five swimmer clients, comprising 114 safe and 103 risky labeled sequences.

In a later evaluation, the classifier correctly classified approximately three-quarters of the test samples. These results demonstrate preliminary feasibility rather than clinical validation.

## 🔬 Initial Research — SwimXYZ

The initial research stage explored synthetic swimming data using the SwimXYZ dataset and a three-level hierarchical federated learning architecture.

The architecture used FedProx at the intermediate aggregation level and FedAvg at the global aggregation level. Multiple machine learning and deep learning architectures were investigated.

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Random Forest | 97.1% | 0.9923 |
| Hierarchical FL — 1D-CNN | 82.3% | 0.9205 |
| Hierarchical FL — 2D-CNN | 80.2% | 0.9058 |
| Logistic Regression | 77.1% | 0.8745 |

These results were obtained using synthetic data and heuristic labels. They are not directly comparable with the real-world SwimFed results.

Transfer to real swimming videos proved challenging due to domain differences, including reflections, splashes, lighting variations, partial submersion, and feature mismatches. These limitations motivated the development of the custom real-world dataset and revised pipeline.

## 🛠️ Technologies

| Category | Technologies and methods |
|---|---|
| Programming | Python |
| Computer vision | OpenCV, YOLOv11 |
| Deep learning | TensorFlow, Keras, 1D-CNN |
| Machine learning | Scikit-learn |
| Data processing | NumPy, Pandas |
| Annotation and model training | Roboflow |
| Federated learning | FedAvg, FedProx, hierarchical FL |
| Experimentation | Google Colab, Jupyter Notebook |
| Evaluation | Precision, recall, F1-score, mAP, ROC-AUC |

## 🚀 Future Work

- Expand the dataset across more swimmers and recording environments.
- Extend the system to additional swimming strokes and camera perspectives.
- Improve robustness against occlusion and water reflections.
- Evaluate generalization to previously unseen swimmers.
- Validate biomechanical risk thresholds with domain experts.
- Investigate stronger privacy mechanisms and real-time coach feedback.

## ⚠️ Research Scope

SwimFed is a research proof of concept intended to flag potentially risky biomechanical patterns for coach review. It does not diagnose injuries or establish an athlete's clinical injury risk. Raw data locality in federated learning does not by itself guarantee complete privacy.

## 🎓 Acknowledgments

Developed as a graduation thesis at the German University in Cairo (GUC).

Special thanks to **Prof. Dr. Mohammed A-M Salem** for his supervision and **Eng. Dinah Waref** for her mentorship throughout the research.
