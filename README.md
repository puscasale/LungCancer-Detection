## Motivation

Early detection of lung cancer is critical for improving patient outcomes, and an AI-driven tool can support radiologists by rapidly and accurately highlighting subtle signs of pulmonary malignancy on CT scans.

## Requirement 1. Problem Definition

### 1.1 Overview

We will build an intelligent system that ingests the public chest CT-scan dataset from Kaggle and automatically detects and characterizes pulmonary nodules, to aid radiologists in early lung cancer diagnosis.

### 1.2 Inputs

•⁠  ⁠*Chest CT-Scan Images (Kaggle ‘mohamedhanyyy/chest-ctscan-images’)*
  - Organized into three splits:
    - *Train/*
    - *Test/*
    - *Valid/*
  - Each split contains four folders corresponding to histological categories:
    1. *adenocarcinoma/*
    2. *large.cell.carcinoma/*
    3. *normal/*
    4. *squamous.cell.carcinoma/*
  - Images are grayscale slices in .png, .jpg format.
  - The folder name serves as the label for each image.
