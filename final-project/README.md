# Video-Based Barbell Squat Form Assessment Using Deep Learning and Human Pose Estimation
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University – Iligan Institute of Technology*  
**Student:** Marcus Miguel L. Cuaton, 2023-1035  
**Semester:** [Pending confirmation of academic year and semester]  
[![Python](https://img.shields.io/badge/Python-3-blue)](https://python.org) [![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)](https://tensorflow.org) [![Keras](https://img.shields.io/badge/Keras-LSTM-red)](https://keras.io) [![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose-green)](https://ai.google.dev/edge/mediapipe/solutions/guide) [![OpenCV](https://img.shields.io/badge/OpenCV-Video-blue)](https://opencv.org)

## Abstract

Manual assessment of barbell back squat execution requires familiarity with exercise mechanics and competition validity criteria. This study develops a proof-of-concept system combining human pose estimation and temporal deep learning for binary squat validity classification. Of 372 source-documented competitive barbell squat repetitions from the Squat_Evaluation repository, 357 were successfully loaded and 356 retained after preprocessing. Four unreliable displacement features were removed, leaving seven temporal movement features standardized to 64 timesteps. Source-group separation produced 153 training, 148 validation, and 55 testing repetitions, with normalization fitted exclusively on training data. An independently implemented TensorFlow/Keras Long Short-Term Memory (LSTM) network containing 20,545 trainable parameters was trained with balanced class weights. Training completed after 13 epochs, with epoch 8 selected based on minimum validation loss. On the held-out test set, the LSTM achieved 54.55% accuracy, 0.5667 precision, 0.5862 recall, and 0.5763 F1-score for the invalid class, compared with 47.27% accuracy for the majority-class baseline. The results demonstrate a functioning temporal classification pipeline but limited generalization across source groups. Independent video inference using MediaPipe Pose and OpenCV remains pending, and the classifier is not intended to replace professional coaching or official powerlifting judging.

*Interim abstract through Stage 5; independent video inference and demonstration results remain pending.*

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)
- [GitHub Pages](#github-pages)

## Introduction
### Problem Statement
Proper barbell back squat execution is important in resistance training and powerlifting. Assessing repetition validity manually requires familiarity with movement mechanics and competition criteria, which may not be readily available to individuals training without supervision. This project proposes a computer vision system that classifies individual barbell back squat repetitions using observable movement characteristics, including squat depth and repetition completion. The intended system is a proof of concept for automated visual feedback, not a substitute for professional coaching or official judging.

### Objectives
- Develop an independently trained deep learning model for binary barbell back squat validity classification.
- Utilize existing labeled temporal movement sequences for model training, for non-commercial academic research within the source license’s permitted scope.
- Implement human pose estimation to extract relevant movement features from prerecorded videos.
- Develop a lightweight LSTM network for temporal movement classification.
- Implement a reproducible preprocessing, training, validation, and testing pipeline.
- Evaluate performance using accuracy, precision, recall, F1-score, and a confusion matrix.
- Develop single-repetition video inference with annotated pose visualization and a prediction score.

*Problem demonstration pending authorized video capture.*

## Related Work
- The Squat_Evaluation project [1] applies temporal pose-derived features and LSTM classification to powerlifting squat validity. It provides the primary data source and informs feature compatibility requirements. This study develops its own training and evaluation pipeline rather than claim the source project's results as its own.
- BlazePose [2] demonstrates a body pose tracking approach for estimating human landmarks. MediaPipe Pose provides a practical pretrained component for extracting pose information from video [3]. Pose estimates are not direct measurements of physical joint mechanics, and their reliability depends on visibility and camera conditions.
- Hochreiter and Schmidhuber [4] introduced LSTM to address difficulties in learning long-term dependencies in recurrent networks. An LSTM is appropriate for this project because squat validity can depend on movement across a sequence rather than a single frame.
- The supplementary squat motion capture repository [5] provides an alternative representation of barbell movement for depth analysis. It has not been combined with the primary dataset because feature, annotation, and permission compatibility have not been established.

The contribution is an undergraduate implementation and evaluation of a pose-based squat classification pipeline, rather than a claim of a novel learning architecture or comprehensive biomechanical assessment.

## Methodology
### Dataset

The primary dataset utilized in this study was obtained from the Squat_Evaluation repository [1], which provides pre-extracted temporal movement features and competition-related validity annotations for barbell back squat repetitions. The source documentation reports 372 original repetitions, consisting of 247 valid and 125 invalid attempts. The dataset was inspected at source commit `6c2b80f3399be01ca53ba7e2a9b28a9c580fa13e`.

**Dataset Acquisition and Inspection**

JSON temporal sequences and CSV annotations were matched using their shared filename bases and repetition identifiers (`rep_id`). The original validity labels were converted into the project's internal representation: valid = 0 and invalid = 1. No existing augmented file pairs were identified or used.

| Dataset measure | Result |
|---|---:|
| Original matched file pairs | 372 |
| Source-documented original repetitions | 372 |
| Successfully loaded repetitions | 357 |
| Initially loaded valid repetitions | 247 |
| Initially loaded invalid repetitions | 110 |
| Documented repetitions not loaded | 15 |
| Loading issue entries | 30 |
| Additional exclusions during preprocessing | 1 |
| **Final usable repetitions** | **356** |
| Final valid repetitions | 246 |
| Final invalid repetitions | 110 |
| Retention relative to documented dataset | 95.70% |
| Temporal frames before preprocessing | 163,286 |
| Explicit missing feature values before preprocessing | 0 |
| Exact duplicate sequences identified before preprocessing | 0 |

Fifteen documented invalid repetitions were not successfully loaded because sequence and annotation alignment could not be established. Loading issue entries are diagnostic events, not a count of unique excluded repetitions. One additional repetition was excluded during preprocessing. The final dataset contains 246 valid and 110 invalid repetitions (69.10% and 30.90%, respectively), indicating that the additional preprocessing exclusion was a valid repetition.

**Temporal Movement Features**

The source dataset contains 11 MediaPipe-derived features. Feature inspection showed that both shoulder displacement features contained 99.73% zero values, while both ankle displacement features were entirely zero. These four features were removed because of their limited variation and the source's documented standing-reference limitations. Seven features were retained in the following order:

| Index | Retained feature | Representation |
|---:|---|---|
| 0 | `left_knee_angle` | Left knee angle (degrees) |
| 1 | `right_knee_angle` | Right knee angle (degrees) |
| 2 | `left_hip_angle` | Left hip angle (degrees) |
| 3 | `right_hip_angle` | Right hip angle (degrees) |
| 4 | `lr_knee_diff` | Absolute bilateral knee-angle difference (degrees) |
| 5 | `left_visibility` | Left-side landmark visibility score |
| 6 | `right_visibility` | Right-side landmark visibility score |

The exact landmark-to-feature calculations must be reproduced and verified during video inference. Removing displacement features limits direct assessment of bar descent and foot movement.

**Data Preprocessing**

The original loaded sequences ranged from 90 to 1,260 frames, with a median length of 420 frames. Zero-valued or otherwise invalid joint-angle observations were treated as unreliable and interpolated using neighboring reliable observations. Invalid visibility values were replaced with zero. A minimum sequence length of five frames and a minimum reliable observation fraction of 80% per body side were used as engineering quality criteria. The bilateral knee-angle difference was recalculated after cleaning.

Each usable sequence was resampled to 64 timesteps through linear interpolation. This standardizes relative movement progress but does not preserve absolute repetition duration. The resulting input shape for each repetition is `(64, 7)`.

**Dataset Splitting and Leakage Prevention**

The original target was a 70/15/15 training, validation, and testing split. The actual split prioritized separation of the available candidate source groups, resulting in 42.98/41.57/15.45 rather than the target proportions. Source 1 was used for training, Source 2 for validation, and Sources 3 and 5 for held-out testing. Available recording metadata (`video_id`) and filename-derived source groups served as grouping proxies.

| Dataset subset | Candidate source groups | Valid | Invalid | Total | Percentage |
|---|---|---:|---:|---:|---:|
| Training | 1 | 110 | 43 | 153 | 42.98% |
| Validation | 2 | 110 | 38 | 148 | 41.57% |
| Testing | 3 and 5 | 26 | 29 | 55 | 15.45% |
| **Total** | | **246** | **110** | **356** | **100.00%** |

The available sample-overlap, recording-group, held-out source-group, and cross-split exact-duplicate checks passed. The final source-group assignments are disjoint across all three subsets, but athlete identities are unavailable; therefore, participant-independent evaluation and the absence of near-duplicate movements cannot be established. The saved split was preserved throughout training and the test set was used for final evaluation, not model selection.

**Feature Normalization and Class Imbalance**

Z-score standardization was performed using `StandardScaler`, fitted exclusively on the training subset. The same fitted parameters were applied to the validation and testing subsets and will be reused during independent video inference. Balanced class weights were calculated from training labels only to address class imbalance: 0.6955 for Valid (0; 110 training samples) and 1.7791 for Invalid (1; 43 training samples). No data augmentation was applied.

The preprocessing pipeline passed all 19 final readiness checks, including input dimensions, binary labels, finite values, dataset separation, and saved artifact integrity. The preprocessing configuration, fitted scaler, processed tensors, and split manifest were saved locally for reproducibility.

The notebook includes aggregate class-distribution, sequence-length, feature-quality, and dataset-split visualizations. Their intended paths are `images/class_distribution.png`, `images/sequence_length_distribution.png`, `images/feature_quality.png`, and `images/dataset_split_distribution.png`. Embed the figures after confirming they exist in the repository. Individual third-party sequence previews remain private.

<!-- Enable after verifying the image files are present in the repository:
![Class Distribution](images/class_distribution.png)
![Sequence Length Distribution](images/sequence_length_distribution.png)
![Feature Quality](images/feature_quality.png)
![Dataset Split Distribution](images/dataset_split_distribution.png)
-->

**Independent Testing and Dataset Reuse**

Authorized side-view barbell back squat videos containing one complete repetition will be used for independent testing. These videos are separate from the pre-extracted training data. The supplementary dataset [5] has not been incorporated.

The dataset is used for non-commercial academic research within the local personal learning and research provision of its proprietary license [6]. The original dataset, source code, documentation, and pretrained checkpoints will not be redistributed. The temporal classifier is independently implemented in TensorFlow/Keras. Cloud execution and distribution of derived model artifacts are not expressly authorized by the license; restricted materials and trained artifacts will remain local.

### Architecture

The system separates pretrained human pose estimation from an independently developed temporal classifier. Only the LSTM classifier was trained for this project; the pretrained pose estimator will be used during Stage 6.

**Model Training Pipeline:** Pre-extracted movement sequences → integrity checks and feature selection → temporal cleaning and resampling → leakage-aware dataset splitting → training-only normalization → LSTM training → validation-based model selection → held-out evaluation.

**Video Inference Pipeline:** Prerecorded side-view video → OpenCV frame extraction → MediaPipe Pose → compatible movement feature extraction → saved preprocessing and normalization → trained LSTM → classification score and annotated pose visualization.

![Proposed system architecture](images/architecture.png)

*Figure: Proposed training and video inference pipelines. Preprocessing, model training, and held-out evaluation are complete; independent video inference is pending.*

**LSTM Classification Model**

The Stage 4 notebook constructs an independent TensorFlow/Keras Sequential model with an input shape of 64 timesteps and seven movement features. An LSTM layer with 64 units learns temporal movement patterns. A dropout layer with a rate of 0.3 provides regularization, followed by a fully connected layer of 32 units with ReLU activation. The output layer consists of one sigmoid neuron producing a score associated with the invalid class. The fixed evaluation threshold is 0.5; the score is not assumed to be a calibrated probability.

| Layer | Output shape | Trainable parameters |
|---|---|---:|
| Input | `(None, 64, 7)` | 0 |
| LSTM | `(None, 64)` | 18,432 |
| Dropout | `(None, 64)` | 0 |
| Dense (ReLU) | `(None, 32)` | 2,080 |
| Dense (Sigmoid) | `(None, 1)` | 33 |
| **Total** | | **20,545** |

The model contains 20,545 trainable parameters, confirmed by the Stage 4 readiness checks and Stage 5 summary. All 10 Stage 4 checks passed, including the forward pass and optimizer configuration.

| Parameter | Value |
|-----------|-------|
| Sequence Length | 64 timesteps (verified in Stage 3) |
| Number of Input Features | 7 (verified in Stage 3) |
| LSTM Units | 64 |
| Dropout Rate | 0.3 |
| Dense Units | 32 (ReLU) |
| Output Units | 1 (Sigmoid) |
| Batch Size | 16 |
| Learning Rate | 0.001 |
| Epochs | 50 maximum; 13 completed |
| Best Epoch | 8 (minimum validation loss) |
| Optimizer | Adam |
| Loss Function | Binary cross-entropy |
| Early Stopping Patience | 5 epochs |
| Checkpoint Monitor | Validation loss |
| Random Seed | 42 |
| Classification Threshold | 0.5 (fixed for evaluation) |
| Class Imbalance Treatment | Balanced training class weights |

Training callbacks included validation-loss checkpointing (`ModelCheckpoint`), early stopping with restoration of best weights (`EarlyStopping`), epoch-level logging (`CSVLogger`), and termination on NaN loss (`TerminateOnNaN`). Class weights were supplied during `model.fit()` rather than evaluation. Model selection used validation data only.

### Training Code Snippet

The following excerpt is from the Stage 4 notebook (Cells 40–41). It constructs and compiles the independent LSTM model using the verified input dimensions and configured hyperparameters. The constants are defined in the preceding notebook cells.

```python
model = keras.Sequential([
    keras.Input(shape=(SEQUENCE_LENGTH, NUM_FEATURES), name='movement_sequence'),
    layers.LSTM(LSTM_UNITS, name='temporal_lstm'),
    layers.Dropout(DROPOUT_RATE, name='regularization'),
    layers.Dense(DENSE_UNITS, activation='relu', name='movement_dense'),
    layers.Dense(1, activation='sigmoid', name='invalid_score')
], name='barbell_squat_lstm')

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=keras.losses.BinaryCrossentropy(),
    metrics=[
        keras.metrics.BinaryAccuracy(name='accuracy', threshold=THRESHOLD),
        keras.metrics.Precision(name='precision_invalid', thresholds=THRESHOLD),
        keras.metrics.Recall(name='recall_invalid', thresholds=THRESHOLD),
        keras.metrics.AUC(name='roc_auc'),
        keras.metrics.AUC(name='pr_auc', curve='PR')
    ]
)
```

The following Stage 5 training call uses the existing split and the configured callbacks:

```python
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=MAX_EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    shuffle=True,
    verbose=1
)
```

Training completed after 13 epochs. The verified checkpoint from epoch 8, with a minimum validation loss of 0.5381, was saved locally as `models/best_lstm.keras` and used for evaluation.

## Experiments & Results
### Metrics

**Training and Validation**

Training run `20261210T143232Z_3119ab43` completed 13 of the configured 50 epochs in 17.15 seconds. The minimum validation loss was 0.5381 at epoch 8; training ended five epochs later, consistent with the configured early stopping patience. The best checkpoint was reloaded and verified before held-out evaluation. The following values are from the training history at the selected epoch, not the last epoch.

| Metric | Train | Val |
|---|---:|---:|
| Loss | 0.5494 | 0.5381 |
| Accuracy | 79.74% | 77.70% |
| Precision (invalid) | 0.7308 | 1.0000 |
| Recall (invalid) | 0.4419 | 0.1316 |
| F1-score (invalid) | 0.5507 | 0.2326 |
| ROC-AUC | 0.8142 | 0.6795 |
| PR-AUC (Keras) | 0.6931 | 0.5306 |

Training F1 is calculated from the reported training precision and recall; validation F1 is taken from the saved checkpoint evaluation. Training metrics reflect the epoch's training history, including the weighted training objective, whereas validation metrics reflect the separate validation subset.

![Training and Validation Loss and Accuracy](images/loss_accuracy.png)

**Majority-Class Baseline and Validation Evaluation**

The baseline predicts Valid (0) for every repetition because Valid is the majority class in the training subset (110 of 153). The fixed baseline was applied to validation and held-out test data. The following validation results use the selected checkpoint and threshold of 0.5.

| Model | Accuracy | Precision (invalid) | Recall (invalid) | F1 (invalid) | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Majority-Class Baseline | 74.32% | 0.0000 | 0.0000 | 0.0000 | 0.4264 | 50.00% |
| LSTM | 77.70% | 1.0000 | 0.1316 | 0.2326 | 0.5511 | 56.58% |

The validation accuracy improvement over the baseline was 3.38 percentage points. The model predicted only five of 38 invalid validation repetitions as invalid, all correctly, indicating low sensitivity despite perfect invalid-class precision on those five predictions.

**Held-Out Test Evaluation**

| Model | Accuracy | Precision | Recall | F1-Score | Inference Time |
|---|---:|---:|---:|---:|---:|
| Majority-Class Baseline | 47.27% | 0.0000 | 0.0000 | 0.0000 | N/A |
| **Proposed LSTM** | **54.55%** | **0.5667** | **0.5862** | **0.5763** | 290.64 ms |

Precision, recall, and F1-score in the main comparison table refer to the invalid class (positive label 1). Zero precision for the baseline follows the zero-division convention when no invalid predictions are made. Both models were evaluated on the same 55 held-out repetitions.

| Additional metric | Majority-Class Baseline | LSTM |
|---|---:|---:|
| Macro precision | 0.2364 | 0.5433 |
| Macro recall | 0.5000 | 0.5431 |
| Macro F1 | 0.3210 | 0.5430 |
| Balanced accuracy | 50.00% | 54.31% |
| ROC-AUC | Not reported | 0.6645 |
| Average precision | Not reported | 0.7872 |
| Binary cross-entropy loss | Not reported | 0.6077 |

**Per-Class Classification Report**

| Model | Class | Precision | Recall | F1-score | Support |
|---|---|---:|---:|---:|---:|
| Baseline | Valid | 0.4727 | 1.0000 | 0.6420 | 26 |
| Baseline | Invalid | 0.0000 | 0.0000 | 0.0000 | 29 |
| Baseline | macro avg | 0.2364 | 0.5000 | 0.3210 | 55 |
| Baseline | weighted avg | 0.2235 | 0.4727 | 0.3035 | 55 |
| LSTM | Valid | 0.5200 | 0.5000 | 0.5098 | 26 |
| LSTM | Invalid | 0.5667 | 0.5862 | 0.5763 | 29 |
| LSTM | macro avg | 0.5433 | 0.5431 | 0.5430 | 55 |
| LSTM | weighted avg | 0.5446 | 0.5455 | 0.5449 | 55 |

**Confusion Matrix**

| Actual class | Baseline: predicted valid | Baseline: predicted invalid | LSTM: predicted valid | LSTM: predicted invalid |
|---|---:|---:|---:|---:|
| Valid (0) | 26 | 0 | 13 | 13 |
| Invalid (1) | 29 | 0 | 12 | 17 |

Rows represent actual labels and columns represent predicted labels; class order is Valid (0), Invalid (1).

![LSTM Confusion Matrix](images/confusion_matrix.png)

![Baseline and LSTM Confusion Matrix Comparison](images/confusion_matrix_comparison.png)

![Baseline and LSTM Metric Comparison](images/baseline_comparison.png)

The LSTM correctly classified 30 of 55 test repetitions, compared with 26 of 55 for the baseline, an improvement of 7.27 percentage points (four additional correct classifications). It detected 17 of 29 invalid repetitions but missed 12; 13 of 26 valid repetitions were incorrectly classified as invalid. The test balanced accuracy of 54.31% and macro F1 of 0.5430 indicate limited generalization despite improvement over the training-majority baseline. Invalid-class recall on validation was only 13.16% (5 of 38), despite 77.70% overall validation accuracy. The training and validation subsets contain approximately 28.10% and 25.68% invalid repetitions, respectively, compared with 52.73% in the test subset. This difference in class composition and the held-out source groups may contribute to the performance differences, but the experiment does not isolate their effects. The effectiveness of individual regularization or class-weighting choices was not established through an ablation study. The fixed threshold was preserved; test results were not used to tune the model.

**Inference Time**

Model-only latency was measured using one preprocessed validation sequence (batch size 1), with 10 warm-up passes and 50 timed synchronous forward passes. Mean latency was 290.64 ms, median 273.12 ms, and 95th percentile 422.82 ms. TensorFlow 2.22.0 reported no visible GPUs during timing. These measurements exclude video decoding, pose estimation, preprocessing, and model loading; they are not end-to-end video inference times.

**Experimental Artifacts and Verification**

The Stage 5 summary reports all 14/14 checks passed, including unchanged preprocessing and split, finite history and metrics, checkpoint verification, complete confusion matrices, fixed threshold, saved figures, and valid timing. The aggregate figures above were reported saved locally; their availability in GitHub must be checked before submission. Additional reported figures are `images/loss_curve.png` and `images/accuracy_curve.png`. The trained checkpoint and sample-level artifacts remain private. Independent video prediction results are not yet available.

**Implementation Status**

| Stage | Status |
|---|---|
| Project and Environment Setup | Completed |
| Dataset Acquisition and Inspection | Completed |
| Data Preprocessing | Completed — 19/19 readiness checks passed |
| LSTM Model Development | Completed — 10/10 checks passed |
| Model Training and Evaluation | Completed — 14/14 checks passed |
| Human Pose Estimation and Video Inference | Pending |
| Final Documentation and Submission | In progress |

### Demo
*Pending successful inference on authorized independent videos using compatible features. Prediction scores will be described as model outputs, not calibrated probabilities unless calibration is performed. A five-minute demonstration and links to existing authorized files will be added after recording.*

## Discussion
- **Strengths:** The preprocessing pipeline retained 356 usable repetitions and established a reproducible seven-feature, 64-timestep representation. The final split separates all candidate source groups, and normalization and class weighting use training data only. The lightweight LSTM successfully completed training and held-out evaluation, improving accuracy from 47.27% to 54.55% and detecting 17 invalid repetitions that the majority baseline missed. The saved model and preprocessing artifacts provide a technical foundation for independent video inference.
- **Limitations:** Predictive performance remains modest: the LSTM missed 12 of 29 invalid test repetitions and incorrectly rejected 13 of 26 valid repetitions. Validation invalid-class recall was only 13.16%, and test balanced accuracy was 54.31%. Source-group separation reduced the training subset to 153 repetitions rather than the initially targeted 70% of the dataset. Class proportions differ between development and test subsets, and the small held-out set contains only 55 repetitions. Athlete identities and diversity remain unknown; recording-group separation does not establish participant independence or rule out near duplicates. Fifteen documented invalid repetitions were not loaded and one valid repetition was excluded during preprocessing, potentially introducing selection bias. Removing displacement features limits direct assessment of bar descent and foot movement; temporal resampling removes absolute duration information. Camera angle, occlusion, unreliable landmarks, differences between competition and gym videos, and two-dimensional pose estimation remain limitations. Feature compatibility and end-to-end video inference are not yet verified.
- **Insights:** The high prevalence of zero-valued displacement features justified reducing the input from 11 to seven features. Validation accuracy alone was misleading given the low invalid-class recall. The held-out ROC-AUC of 0.6645 suggests some ability to rank invalid repetitions above valid repetitions, but the fixed-threshold results do not support reliable standalone assessment. Class weighting, dropout, and early stopping were implemented, but their individual effects cannot be established without controlled comparisons. Model-only timing was measured separately from video inference. Further development should preserve the test split and use validation-only model selection; the current test results should not be used to tune the classifier.

## Ethical Considerations
- **Bias:** The training data may not represent all body proportions, lifting styles, camera conditions, or participant groups. Performance beyond the evaluated population cannot be assumed.
- **Privacy:** Independent videos will be collected with participant consent, stored privately, and published only with authorization. The original dataset and restricted source materials will not be redistributed. Model artifacts and any figures containing restricted sample-level data will remain private. Only independently produced and publishable aggregate findings and authorized demonstrations will be included.
- **Misuse:** The system is a research proof of concept. Its output is not medical advice, injury prediction, professional coaching, or an official powerlifting ruling.

## Conclusion
*Interim conclusion through Stage 5.* This study established a reproducible preprocessing, training, and evaluation pipeline for binary barbell back squat validity classification. Of 372 source-documented repetitions, 356 were retained, with seven movement features standardized to 64 timesteps. An independent TensorFlow/Keras LSTM with 20,545 trainable parameters was trained for 13 epochs, with the best checkpoint selected at epoch 8. The held-out test accuracy was 54.55%, compared with the majority-class baseline of 47.27%. Invalid-class precision, recall, and F1-score were 0.5667, 0.5862, and 0.5763, respectively. All 14 Stage 5 verification checks passed.

The results demonstrate technical feasibility for temporal classification and a modest improvement over the baseline, but do not establish a reliable coaching or judging system. The remaining objective is to reproduce compatible MediaPipe features from authorized independent videos and verify annotated video inference. Future improvements include larger participant-separated datasets, improved robustness to camera perspective and landmark quality, and movement representations that better capture depth, displacement, and timing. Independent video inference and the final demonstration remain pending.

## Installation

1. Clone the project repository:
   ```bash
   git clone https://github.com/LearningwithMakikoy/CSC173_FINALPROJECT.git
   cd CSC173_FINALPROJECT
   ```
   On Windows, if the original proposal filename still contains a colon, rename it through the GitHub web interface before cloning.
2. Create and activate a local Python virtual environment and install the project dependencies. For Windows Git Bash, using Python 3.11 if installed:
   ```bash
   py -3.11 -m venv .venv
   source .venv/Scripts/activate
   python -m pip install -r requirements.txt
   python -m pip install ipykernel
   python -m pip check
   ```
3. Review the source license [6] and obtain the data separately for permitted local research. To reproduce the inspected source revision:
   ```bash
   mkdir -p data
   git clone https://github.com/Kosuke-0305/Squat_Evaluation.git data/Squat_Evaluation
   git -C data/Squat_Evaluation checkout 6c2b80f3399be01ca53ba7e2a9b28a9c580fa13e
   ```
   Do not commit the third-party dataset, source code, or checkpoints.
4. Open `notebooks/squat_assessment.ipynb` in VS Code or Jupyter and select the local virtual environment kernel. Execute the environment, dataset inspection, and preprocessing sections in order. Google Colab may be used for dependency or synthetic-data checks; actual restricted data processing is intended to remain local.
5. Run Stage 3 through Cell 36. The preprocessing configuration (`models/preprocessing_config.json`), fitted scaler (`models/scaler.joblib`), processed dataset (`local_outputs/processed_dataset.npz`), and summary (`local_outputs/stage3_summary.json`) are local artifacts. Stage 4 Cells 37–44 reload these files, configure the validation baseline and LSTM, and perform readiness checks without fitting the model.
6. Execute Stage 5 Cells 45–55 to train and evaluate the LSTM using the saved split. The completed run selected the best validation-loss checkpoint and saved it as `models/best_lstm.keras`; the evaluation summary is stored locally at `local_outputs/stage5_summary.json`. Preserve the existing evaluated run rather than retraining to improve test results. Aggregate figures are reported saved in `images/`.
7. Stage 6 will load the existing checkpoint, `models/preprocessing_config.json`, and `models/scaler.joblib` for independent video inference. Instructions for actual video processing will be added after verification. Authorized demonstrations will be stored in `demo/`. Restricted artifacts are not distributed; no trained model download is provided.

**requirements.txt (provisional dependencies; exact tested versions pending):**
```text
tensorflow
keras
mediapipe
opencv-contrib-python
numpy
pandas
scikit-learn
matplotlib
joblib
```

`joblib` is used for the saved normalization scaler. The Stage 5 timing environment reported TensorFlow 2.22.0 and no visible GPUs. Exact versions of the remaining dependencies and the training device are not available in the supplied summary.

## References
[1] K. Katsunuma, “Squat_Evaluation,” GitHub repository. [Online]. Available: https://github.com/Kosuke-0305/Squat_Evaluation

[2] V. Bazarevsky et al., “BlazePose: On-device real-time body pose tracking,” arXiv:2006.10204, 2020. [Online]. Available: https://arxiv.org/abs/2006.10204

[3] Google AI Edge, “Pose Landmarker.” [Online]. Available: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker

[4] S. Hochreiter and J. Schmidhuber, “Long short-term memory,” *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997, doi: 10.1162/neco.1997.9.8.1735.

[5] jucamohedano, “squats_project_v2,” GitHub repository. [Online]. Available: https://github.com/jucamohedano/squats_project_v2

[6] K. Katsunuma, “Squat Validity Judgment using LSTM — Proprietary License,” 2026. [Online]. Available: https://github.com/Kosuke-0305/Squat_Evaluation/blob/main/LICENSE

## GitHub Pages
Pending configuration. After permitted content is ready, open repository Settings → Pages → Deploy from a branch, select `main` and `/ (root)`, and save. Verify the deployed URL before adding it here.
