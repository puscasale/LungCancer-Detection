## Motivation

Early detection of lung cancer is critical for improving patient outcomes, and an AI-driven tool can support radiologists by rapidly and accurately highlighting subtle signs of pulmonary malignancy on CT scans.

## Requirement 1. Problem Definition

### 1.1 Overview

We will build an intelligent system that ingests the public chest CT-scan dataset from Kaggle and automatically detects and characterizes pulmonary nodules, to aid radiologists in early lung cancer diagnosis.

### 1.2 Inputs

•⁠ ⁠*Chest CT-Scan Images (Kaggle ‘mohamedhanyyy/chest-ctscan-images’)*

- Organized into three splits:
  - _Train/_
  - _Test/_
  - _Valid/_
- Each split contains four folders corresponding to histological categories:
  1. _adenocarcinoma/_
  2. _large.cell.carcinoma/_
  3. _normal/_
  4. _squamous.cell.carcinoma/_
- Images are grayscale slices in .png, .jpg format.
- The folder name serves as the label for each image.

### 1.3 Outputs

For each input study (one or more contiguous CT slices):

1. **Localization**: 3D bounding boxes or 2D masks for all detected pulmonary nodules.
2. **Classification**: probability score of malignancy for each detected nodule (e.g., 0–1).

### 1.4 Why AI Is Needed

- **Volume & complexity**: Manual review of dozens of slices per patient is time-consuming (>30 min/study) and prone to fatigue.
- **Subtle patterns**: Early-stage nodules can be very small or low-contrast, making rule-based detection unreliable.
- **Consistency**: A trained deep-learning model delivers uniform sensitivity and specificity across cases.
- **Clinical impact**: Automated pre-screening can flag high-risk cases for immediate radiologist review, improving early detection rates and patient outcomes.

## 2. Input Data Analysis

### 2.1 Data Types

- **Modality:** 2D grayscale CT‐slice images (.png, .jpg)
- **Format:** Organized in three directory splits (`Train/`, `Valid/`, `Test/`), each containing four class subfolders:
  - `adenocarcinoma/`
  - `large.cell.carcinoma/`
  - `normal/`
  - `squamous.cell.carcinoma/`

### 2.2 Data Volume

- *Total images:* ~1 000 CT slices
- *Split sizes (approximate):*
  - *Train:* 70 %
  - *Valid:* 10 %
  - *Test:* 20 %

### 2.3 Class & Split Distribution

- *Overall class balance:* Each of the four histological categories represents roughly 25 % of the total dataset.
- *Per-split distribution:* Within each split (Train/Valid/Test), images are approximately evenly distributed across the four classes

## Impact and Problem Areas Addressed

- *Health & Well-Being*  
  Helps catch lung cancer at an early stage—when treatments are most effective—thereby improving patient survival rates and quality of life.

- *Clinical Efficiency*  
  Automates slice-by-slice review of CT scans, cutting down radiologists’ workload and turnaround time from an hour per study to just minutes.  

- *Diagnostic Accuracy*  
  Highlights subtle or low-contrast nodules that a fatigued reader might miss, reducing false negatives and ensuring more consistent readings.  

- *Research & Innovation*  
  Provides a benchmark dataset and evaluation pipeline for future AI methods, fostering ongoing improvements in medical imaging and cancer diagnostics.  


## Project Authors

This work was developed by:

- Alexandra Cristina Pușcaș
- Bianca Gabriela Pulpă
- Bogdan Călin Florin Rebeleș  
  Computer Science students at Babeș Bolyai University