# CSC173 Deep Computer Vision Project Proposal

**Student:** Marcus Miguel L. Cuaton, 2023-1035  
**Date:** 12/05/2026

## 1. Project Title

**Video-Based Barbell Squat Form Assessment Using Deep Learning and Human Pose Estimation**

## 2. Problem Statement

Proper barbell squat technique is important for effective resistance training and powerlifting. However, manually assessing squat execution requires knowledge of exercise mechanics, particularly for individuals training without professional supervision. This project aims to develop a computer vision system that analyzes barbell back squat recordings and classifies squat execution as valid or invalid based on observable movement characteristics, such as squat depth and repetition completion. By utilizing human pose estimation and deep learning, the system aims to provide automated visual feedback, making basic barbell squat assessment more accessible to gym-goers and powerlifters.

## 3. Objectives

- Develop and train a deep learning model capable of classifying barbell back squat execution as valid or invalid.
- Utilize publicly accessible pre-extracted temporal movement features and labeled barbell squat repetitions for model training.
- Implement human pose estimation to extract relevant body landmarks, joint angles, and movement characteristics from video recordings.
- Develop a lightweight Long Short-Term Memory (LSTM) network to analyze temporal squat movement sequences.
- Implement a complete training pipeline, including data preprocessing, feature normalization, model training, validation, and evaluation.
- Evaluate model performance using accuracy, precision, recall, F1-score, and a confusion matrix.
- Develop a video inference pipeline that provides classification results and annotated body landmark visualization.

## 4. Dataset Plan

### Primary Source

**Squat Evaluation – Powerlifting Squat Validity Dataset**

[https://github.com/Kosuke-0305/Squat_Evaluation](https://github.com/Kosuke-0305/Squat_Evaluation)

Dataset directory:  
[https://github.com/Kosuke-0305/Squat_Evaluation/tree/main/data](https://github.com/Kosuke-0305/Squat_Evaluation/tree/main/data)

- Contains 372 labeled competitive barbell squat repetitions.
- Includes 247 valid and 125 invalid squat repetitions.
- Provides pre-extracted temporal movement features obtained through MediaPipe pose estimation.
- Contains 11 movement features intended for temporal squat validity classification.
- Provides data in JSON and CSV formats.
- Includes annotations associated with insufficient squat depth, incomplete lockout, bar descent during ascent, and other competition-related deviations.
- Will serve as the primary source for training and evaluating the proposed LSTM model, subject to applicable dataset reuse permissions.

### Supplementary Source

**Powerlifting Squat Depth – Motion Capture Dataset**

[https://github.com/jucamohedano/squats_project_v2](https://github.com/jucamohedano/squats_project_v2)

- Contains barbell squat motion capture recordings from six participants.
- Includes squat recordings performed with 70 kg and 100 kg barbell loads.
- Provides temporal three-dimensional body marker coordinates and squat depth validity measurements in CSV format.
- May be utilized for supplementary squat depth analysis or validation if the movement features can be standardized with the primary dataset and reuse is permitted.

### Additional Data Collection

A limited number of manually recorded side-view barbell back squat videos will be collected from consenting participants for independent testing and demonstration.

These recordings will primarily be used to evaluate the video inference pipeline rather than serve as the main training dataset.

### Classes

- **Valid Barbell Squat**
- **Invalid Barbell Squat**

### Acquisition

- Download and inspect the primary dataset from its GitHub repository.
- Review dataset documentation, feature definitions, annotations, and applicable reuse permissions.
- Extract labeled temporal movement sequences from the available JSON and CSV files.
- Normalize movement features and standardize sequence lengths for LSTM training.
- Address class imbalance using appropriate class weighting or training-data augmentation.
- Separate training, validation, and testing samples by participant or original recording where identifiers are available.
- Collect supplementary barbell back squat videos for independent inference and demonstration.
- Exclude bodyweight squats, front squats, goblet squats, and other squat variations.

**Dataset Limitation:** The primary dataset provides pre-extracted temporal movement features rather than original video recordings. Therefore, the video inference pipeline must reproduce compatible movement features using MediaPipe. The supplementary dataset will only be incorporated if its feature definitions and annotations are compatible with the primary dataset. Both datasets are publicly accessible, but their respective reuse permissions must be verified before incorporation into the study.

## 5. Technical Approach

### Architecture Sketch

**Model Training Pipeline**

Pre-extracted Barbell Squat Dataset  
(JSON and CSV temporal movement features)

↓

Data Preprocessing  
(Feature selection, normalization, and sequence standardization)

↓

Dataset Splitting  
(Training, validation, and testing)

↓

Deep Learning Model  
(Lightweight LSTM network)

↓

Model Evaluation  
(Accuracy, precision, recall, F1-score, and confusion matrix)

↓

Trained Barbell Squat Classification Model

---

**Video Inference Pipeline**

Input Barbell Squat Video  
(Prerecorded side-view barbell back squat)

↓

Video Preprocessing  
(OpenCV frame extraction and resizing)

↓

Human Pose Estimation  
(MediaPipe Pose landmark detection)

↓

Feature Extraction  
(Joint angles, relative squat depth, and compatible temporal movement features)

↓

Temporal Sequence Preparation  
(Feature normalization and sequence standardization)

↓

Trained LSTM Model  
(Binary barbell squat validity classification)

↓

Assessment and Visual Feedback  
(Valid or invalid classification, confidence score, and annotated pose visualization)

### Model

MediaPipe Pose will serve as the pretrained human pose estimation model, while a lightweight Long Short-Term Memory (LSTM) network will be independently implemented and trained for temporal barbell squat validity classification.

The proposed LSTM architecture will consist of:

- Input layer containing fixed-length temporal movement sequences.
- LSTM layer with 64 units.
- Dropout layer for regularization.
- Dense layer with 32 units and ReLU activation.
- Output layer with sigmoid activation for binary classification.

The model architecture and hyperparameters may be adjusted based on the dataset characteristics and validation performance.

### Framework

- Python
- TensorFlow/Keras
- OpenCV
- MediaPipe
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

### Hardware

Google Colab with GPU acceleration, where available, will be utilized for data preprocessing, model training, evaluation, and inference.

## 6. Expected Challenges & Mitigations

- **Challenge:** Limited availability of labeled barbell squat video datasets.  
  **Solution:** Utilize an existing pre-extracted temporal barbell squat dataset as the primary training source and collect a limited number of supplementary videos for inference testing.
- **Challenge:** Class imbalance between valid and invalid squat repetitions.  
  **Solution:** Apply class weighting or appropriate training-data augmentation and evaluate performance using precision, recall, and F1-score alongside accuracy.
- **Challenge:** Differences between existing dataset features and newly extracted MediaPipe features.  
  **Solution:** Review and reproduce the primary dataset's feature extraction methods to maintain consistency between model training and video inference.
- **Challenge:** Small dataset size and potential model overfitting.  
  **Solution:** Implement a lightweight LSTM architecture, dropout regularization, early stopping, and appropriate validation techniques.
- **Challenge:** Variations in camera angles, individual squat mechanics, and body proportions.  
  **Solution:** Normalize body landmarks and movement features while prioritizing compatible side-view recordings for independent testing.
- **Challenge:** Variations in squat repetition duration.  
  **Solution:** Standardize temporal movement sequences through resampling or padding before model training and inference.
- **Challenge:** Potential data leakage between training and testing samples.  
  **Solution:** Separate repetitions according to participant identity or original recording where available and apply data augmentation only to training samples.
- **Challenge:** Dataset licensing and reuse restrictions.  
  **Solution:** Review the applicable licensing terms before dataset utilization and incorporate only data permitted for the intended academic purpose.
- **Challenge:** Limitations of two-dimensional pose estimation in assessing three-dimensional biomechanics.  
  **Solution:** Restrict assessment to observable movement characteristics and avoid presenting classification results as definitive biomechanical or medical assessments.
- **Challenge:** Limited time given for individual development timeframe.  
  **Solution:** Prioritize existing pre-extracted movement data, binary classification, lightweight model training, and basic video inference while excluding real-time processing, application development, and detailed technique-error classification.

