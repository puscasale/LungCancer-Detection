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

For each input study (one CT slice):

1. **Classification**:  
   A label indicating which of the four histological categories the slice belongs to:
   - `normal`
   - `adenocarcinoma`
   - `large.cell.carcinoma`
   - `squamous.cell.carcinoma`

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

- _Total images:_ ~1 000 CT slices
- _Split sizes (approximate):_
  - _Train:_ 70 %
  - _Valid:_ 10 %
  - _Test:_ 20 %

### 2.3 Class & Split Distribution

- _Overall class balance:_ Each of the four histological categories represents roughly 25 % of the total dataset.
- _Per-split distribution:_ Within each split (Train/Valid/Test), images are approximately evenly distributed across the four classes

## Impact and Problem Areas Addressed

- _Health & Well-Being_  
  Helps catch lung cancer at an early stage—when treatments are most effective—thereby improving patient survival rates and quality of life.

- _Clinical Efficiency_  
  Automates slice-by-slice review of CT scans, cutting down radiologists’ workload and turnaround time from an hour per study to just minutes.

- _Diagnostic Accuracy_  
  Highlights subtle or low-contrast nodules that a fatigued reader might miss, reducing false negatives and ensuring more consistent readings.

- _Research & Innovation_  
  Provides a benchmark dataset and evaluation pipeline for future AI methods, fostering ongoing improvements in medical imaging and cancer diagnostics.

## 3. Developing the Application

This section describes the standalone desktop application which allows a user to load a single chest CT slice and receive an AI-based prediction of whether the image shows normal lung tissue or one of three types of lung cancer. The application is built using Python and Tkinter for the graphical interface, and it loads the pre-trained CNN model to perform inference.

### 3.1 User Workflow

1. **Launch the Application**

   - The user runs `lung_cancer_detection_app.py` from the command line or by double-clicking its icon.
   - A window appears with a title bar (“Lung Cancer Detection”), a “Load Image” button, and a blank area reserved for displaying the chosen CT slice and prediction results.

2. **Loading a CT Slice**

   - When the user clicks the **Load Image** button, a standard file‐open dialog is displayed, allowing selection of a single image file (`.png` or `.jpg`).
   - The selected file path is passed to the preprocessing module (which handles contrast enhancement, noise reduction, resizing/padding, and normalization).

3. **Preprocessing Pipeline (Behind the Scenes)**

   - The application converts the loaded image to a consistent grayscale array.
   - Adaptive histogram equalization (CLAHE) is applied to increase local contrast, making nodules more visible.
   - A small Gaussian blur is applied to reduce high-frequency noise.
   - The image is resized to a fixed resolution (448×318) with letterboxing (padding) so as not to distort the original aspect ratio.
   - Pixel intensity values are normalized to the [0, 1] range.
   - Finally, the image array is reshaped into a four‐dimensional tensor (1, 318, 448, 1), which is the required input format for the CNN model.

4. **Model Inference**

   - Once preprocessing is complete, the application passes the tensor to the pre-loaded Keras model (the VGG-ish extended network trained on the CT dataset).
   - The model computes a softmax probability distribution over the four classes: `normal`, `adenocarcinoma`, `large.cell.carcinoma`, and `squamous.cell.carcinoma`.
   - The class with the highest softmax score is taken as the prediction.

5. **Displaying Results**
   - In the same application window, the preprocessed CT slice is displayed as a thumbnail (resized to fit a 300×300‐pixel frame).
   - Below or beside the image preview, a text label shows:
     ```
     Predicted Class: <class_name>
     ```
     where `<class_name>` is one of the four histological categories.
   - If preprocessing fails (e.g., the file is not a valid image), the application displays an error message (“Error: Unable to process this image”).

### 3.2 Application Components

- **GUI Layer (Tkinter)**

  - A main window containing:
    - A title label at the top (“Lung Cancer Detection”).
    - A “Load Image” button that triggers the file‐open dialog.
    - An image frame in the middle that will show the CT slice thumbnail.
    - A result label below the image that displays the predicted class and confidence scores.
  - All GUI elements use a consistent font and color scheme to remain user-friendly and visually clear.

- **Preprocessing Module**

  - A standalone function is responsible for:
    1. Loading the selected image from disk into a NumPy array.
    2. Converting it to grayscale if necessary.
    3. Applying CLAHE for local contrast enhancement.
    4. Applying Gaussian blur to reduce noise.
    5. Resizing and adding padding to achieve a final fixed resolution of 448×318.
    6. Normalizing pixel intensities and reshaping the array to match the model’s input shape.
  - This module returns a (1, 318, 448, 1) tensor ready for inference.

- **Inference Module**

  - At application startup, the pre-trained CNN model (saved in `lung_cancer_model.h5`) is loaded into memory.
  - When the preprocessed tensor is passed in, the model’s `predict()` method returns a softmax vector of length 4.
  - The predicted index is converted back to a human-readable class name using an inverse label mapping (e.g., `0 → "normal"`, `1 → "adenocarcinoma"`, etc.).

- **Result Display Module**
  - Takes the predicted class name and confidence values and updates the GUI text label accordingly.
  - Resizes the original CT slice to a thumbnail and displays it within a bordered frame in the application window.
  - If an error is detected at any stage (preprocessing or inference), an error message is shown instead of a prediction.

### 3.3 How the Application Uses the AI Model

1. **Model Loading**

   - The Keras model file (`lung_cancer_model.h5`) was created by training and saving the VGG-ish extended network on the CT dataset.
   - On launch, the application loads this model exactly once, so all subsequent predictions reuse the same in-memory weights.

2. **Data Flow**

   - **Step 1:** User selects a CT slice from their local file system.
   - **Step 2:** The file path is sent to the preprocessing function, which produces a standardized tensor.
   - **Step 3:** The tensor is fed to `model.predict()`, which outputs a 4‐element softmax vector.
   - **Step 4:** The AI returns a single predicted label (the index of the highest probability).
   - **Step 5:** The GUI updates to show the image thumbnail and a text label like:
     ```
     Predicted Class: adenocarcinoma
     ```

3. **User Feedback**
   - After each prediction, the user can load another image and immediately see the new result.

## 4. Developing the AI Model and Evaluating Its Performance

### 4.1 What architecture does the AI model use?

The chosen model is a straightforward convolutional neural network (CNN) consisting of two convolutional blocks followed by a small fully connected classifier. Specifically:

1. **Input Layer** accepts a single grayscale CT slice resized to 448×318 pixels and shaped as (448, 318, 1).
2. **First Convolutional Block**
   - A 2D convolutional layer with 32 filters, each of size 3×3, using ReLU activation.
   - A 2×2 max-pooling layer to downsample spatial dimensions by a factor of 2.
3. **Second Convolutional Block**
   - A 2D convolutional layer with 64 filters, each of size 3×3, using ReLU activation.
   - A 2×2 max-pooling layer to further reduce spatial dimensions.
4. **Flatten Layer** converts the final feature maps into a one-dimensional vector.
5. **Dense Layer** with 64 units and ReLU activation, serving as a compact, fully connected hidden layer.
6. **Output Layer** with 4 units and softmax activation, producing a probability distribution over the four classes (normal, adenocarcinoma, large cell carcinoma, squamous cell carcinoma).

This architecture has on the order of a few hundred thousand parameters—small enough to train quickly on CPU/GPU yet expressive enough to capture relevant features for slice-level classification.

### 4.2 What setup (parameters & hyperparameters) is used for training and validation?

- **Optimizer:** Adam with the default learning rate (1×10⁻³).
- **Loss Function:** Sparse Categorical Crossentropy, appropriate for integer-encoded class labels.
- **Metrics:**
  - **Accuracy** is tracked during both training and validation to monitor overall correctness.
  - **Precision:** after each epoch, the proportion of true positives over all predicted positives is computed separately for each of the four classes.
  - **Recall:** after each epoch, the proportion of true positives over all actual positives is computed separately for each class.
  - **F1-score:** computed at the end of training to balance precision and recall for each class.
- **Batch Size:** 32 images per batch.
- **Number of Epochs:** 10 epochs in total; training was monitored on validation loss to ensure no overfitting.
- **Data Splits:**
  - Training set: 70% of available images.
  - Validation set: 10% of images, used to track performance after each epoch.
  - Test set: 20% of images, held out for final evaluation once training and validation are complete.
- **Augmentation:**
  - Basic preprocessing (contrast enhancement, noise reduction, resizing, normalization) was applied to every image before feeding it into the network.

### 4.3 What performance metrics are monitored?

- **Validation Accuracy:** The primary metric, tracking the proportion of correctly classified validation slices after each epoch.
- **Classification Report on Validation Set:** After training, a detailed breakdown of precision, recall, and F1-score for each of the four classes was computed.
- **Confusion Matrix on Validation Set:** A 4×4 matrix of counts showing how many true instances of each class were predicted as each possible class, revealing common misclassification patterns (e.g., adenocarcinoma vs. large cell carcinoma).
- **Final Test Metrics:** Once training concluded, the model was evaluated on the held-out test set to report unbiased:
  - Test accuracy.
  - Precision (macro average) across all classes.
  - Recall (micro average) aggregated over all classes.
  - F1-score (weighted) accounting for each class’s support.
  - A final confusion matrix on the test set to illustrate real-world performance.

Throughout training, validation loss and validation accuracy curves were checked to confirm that the model converged without overfitting.

## 5. Model Improvements and Analysis

During development, we conducted two sets of experiments to improve performance and identify the best architecture:

1. **Hyperparameter Grid Search on the Base CNN**
2. **Architectural Comparison: VGG-ish Extended vs. MobileNet-inspired vs. Base CNN**

---

### 5.1 Hyperparameter Grid Search on the Base CNN

#### 5.1.1 Search Setup

- **Base architecture**:
  - Two convolutional blocks (Conv2D→ReLU→MaxPooling) with 32 and 64 filters, followed by a 64-unit dense layer and a 4-unit softmax output.
- **Tunable parameters and values**:
  - **Convolutional filters**: [32, 64] for the first block (second block has double the first, i.e. 64 or 128).
  - **Dense units**: [64, 128] in the fully connected layer.
  - **Dropout rate**: [0.0, 0.3] applied before the final softmax.
  - **Optimizer**: Adam (default learning rate) or RMSprop (default learning rate).
  - **Batch normalization**: [False, True] after each convolutional block when enabled.
- **Training setup for each combination**:
  - 5 epochs on the training split.
  - Batch size 32.
  - Validation accuracy and loss monitored on the held-out validation split (20% of data).

#### 5.1.2 Observations

- **Best hyperparameter combination**:
  - **Filters=32 (→64 in second block)**
  - **Dense units=128**
  - **Dropout=0.0** (i.e. no dropout in this simple model)
  - **Optimizer=Adam**
  - **BatchNorm=False**
  - _Result_: Validation accuracy ≈ 0.79, precision ≈ 0.82 (macro), recall ≈ 0.79 (micro), F1 ≈ 0.79 (weighted).
- **Effects of individual choices**:
  - **Increasing dense units from 64→128** consistently improved F1-score by 3–5% across most filter/dropout combinations.
  - **Applying dropout 0.3** sometimes reduced overfitting but cost overall accuracy; the dataset was small enough that a 0.3 dropout tended to underfit.
  - **Using RMSprop** generally underperformed compared to Adam in both accuracy and class-balanced metrics.
  - **Batch normalization** after convolutional layers often caused training instability with this small dataset; when enabled, validation accuracy dropped sharply (overfitting to one or two classes).

---

### 5.2 Architectural Comparison

After identifying the best hyperparameters for the two-block CNN, we evaluated two more complex architectures on the same data split:

1. **VGG-ish Extended Model**

   - Three convolutional blocks:
     - Block 1: two Conv2D(32→32) + MaxPooling + 25% dropout
     - Block 2: two Conv2D(64→64) + MaxPooling + 25% dropout
     - Block 3: two Conv2D(128→128) + MaxPooling + 25% dropout
   - A 256-unit dense layer + 50% dropout before the final softmax.
   - **Result** on validation:
     - Accuracy 0.75,
     - Precision 0.80 (macro),
     - Recall 0.75 (micro),
     - F1 0.75 (weighted).
   - **Trade-offs**:
     - High capacity: ~2 million parameters, risk of overfitting.
     - Took ≈4× longer per epoch than the base model.
     - Improved class recall for underrepresented classes (e.g., squamous cell carcinoma) but worsened precision on “large cell carcinoma.”
     - Overall balanced performance but slightly lower aggregate F1 (0.75) compared to the optimized base CNN (0.79).

2. **MobileNet-Inspired Separable-Conv Model**
   - Three SeparableConv2D blocks:
     - Block 1: SeparableConv2D(32) + MaxPooling
     - Block 2: SeparableConv2D(64) + MaxPooling
     - Block 3: SeparableConv2D(128) + MaxPooling
   - A 256-unit dense layer + 50% dropout before the final softmax.
   - **Result** on validation:
     - Accuracy 0.81 after 10 epochs,
     - Precision 0.77 (macro),
     - Recall 0.81 (micro),
     - F1 0.75 (weighted).
   - **Trade-offs**:
     - Fewer parameters than VGG-ish but more than the base CNN.
     - Faster training than VGG-ish but still ≈2× slower than the base CNN.
     - High recall on “adenocarcinoma” but prone to misclassify “normal” vs. “large cell carcinoma” in some cases, as seen in its confusion matrix.

---

### 5.3 Final Model Selection and Rationale

After comparing all experiments, we selected the **two-block base CNN with filters=32→64, dense=128, dropout=0.0, optimizer=Adam, no batch normalization** as the final model. The rationale:

- **Highest Weighted F1-Score (≈ 0.79)** across all classes on validation.
- **Balanced Precision & Recall**: class-level metrics remained above 0.70 for every category, minimizing the risk of systematically missing any cancer subtype.
- **Efficiency**:
  - Fastest training and inference.
  - ≈ 100 ms per forward pass on a mid-range GPU, suitable for real-time inference in the mini-app.
- **Simplicity**:
  - Fewer parameters (≈ 0.2 million) reduces overfitting risk on a relatively small CT-slice dataset.
  - Easier to deploy and maintain within the application than a large VGG-ish or separable conv architecture.
- **Empirical Performance**:
  - Outperformed the VGG-ish model in weighted F1 by 4 points.
  - Outperformed the MobileNet-inspired model in weighted F1 by ≈ 3 points despite having fewer layers.
- **Consistent Class Distribution**:
  - By inspecting confusion matrices, the base CNN achieved fewer extreme misclassifications (e.g., adenocarcinoma → normal) than the two alternative architectures.

In summary, exhaustive hyperparameter tuning on the base CNN revealed that a modest two-block network with 32→64 filters and a 128-unit dense layer (no dropout) produced the best trade-off between accuracy, balanced class performance, and computational efficiency. Although deeper VGG-ish and separable-conv variants showed strengths on certain subtypes, they underperformed overall or required significantly more compute. Therefore, the optimized base CNN was adopted as the final, production-ready model.

## Teaser
[Lung Cancer Detection - Teaser](https://youtu.be/7wmprAgTg4w)

## Project Authors

This work was developed by:

- Alexandra Cristina Pușcaș
- Bianca Gabriela Pulpă
- Bogdan Călin Florin Rebeleș  
  Computer Science students at Babeș Bolyai University
