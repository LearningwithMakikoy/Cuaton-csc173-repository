# CSC173 Deep Computer Vision Project Progress Report
**Student:** Marcus Miguel L. Cuaton, 2023-1035  
**Date:** December 10, 2026 (Stage 5 update)  
**Repository:** [CSC173_FINALPROJECT](https://github.com/LearningwithMakikoy/CSC173_FINALPROJECT)

## 📊 Current Status
| Milestone | Status | Notes |
|---|---|---|
| Environment Setup | ✅ Completed | Python environment and initial execution checks completed |
| Dataset Preparation | ✅ Completed | 357 initially loaded; 356 retained after preprocessing |
| Data Preprocessing | ✅ Completed | Seven features, 64 timesteps; 19/19 checks passed |
| LSTM Model Development | ✅ Completed | 20,545 trainable parameters; 10/10 checks passed |
| Initial Training | ✅ Completed | 13 epochs; best checkpoint at epoch 8 |
| Baseline Evaluation | ✅ Completed | Validation and held-out comparisons completed |
| Held-Out Test Evaluation | ✅ Completed | LSTM accuracy 54.55%; baseline accuracy 47.27%; 14/14 Stage 5 checks passed |
| Model Fine-tuning | Not performed | Fixed threshold retained; no test-driven tuning |
| Video Inference | ⏳ Pending | Requires verification of compatible MediaPipe-derived features |
| Final Documentation and Demonstration | ⏳ In Progress | Stage 5 results documented; Stage 6 and demo pending |

## 1. Dataset Progress
- **Total repetitions:** 372 source-reported original samples (247 valid and 125 invalid). Initial inspection successfully loaded 357 repetitions (247 valid and 110 invalid), with 15 documented invalid repetitions not successfully loaded. One further repetition was excluded during preprocessing, leaving 356 usable repetitions (95.70% of the documented dataset).
- **Final class distribution:** 246 valid (69.10%) and 110 invalid (30.90%) repetitions. The additional preprocessing exclusion was a valid repetition.
- **Train/Val/Test split:** Actual 42.98/41.57/15.45, prioritizing candidate source-group separation over the original 70/15/15 target. Source 1 is used for training, Source 2 for validation, and Sources 3 and 5 for held-out testing. Available leakage checks passed, but participant independence could not be verified.
- **Classes implemented:** Valid Barbell Squat (0) and Invalid Barbell Squat (1).
- **Original input features:** 11 MediaPipe-derived temporal movement features.
- **Selected input features:** Seven — bilateral knee and hip angles, bilateral knee-angle difference, and bilateral landmark visibility scores.
- **Preprocessing applied:** Exclusion of four uninformative displacement features, interpolation of unreliable joint-angle observations, quality filtering, linear temporal resampling to 64 timesteps, recalculation of knee-angle differences, and Z-score standardization using training-only statistics.
- **Class imbalance treatment:** Balanced training class weights of 0.6955 (valid) and 1.7791 (invalid); no augmentation applied.
- **Final model input:** `(64, 7)` per repetition.
- **Verification:** All 19 Stage 3 readiness checks passed, including input dimensions, finite values, binary labels, leakage checks, and saved artifact integrity.

| Dataset subset | Candidate source groups | Valid | Invalid | Total | Percentage |
|---|---|---:|---:|---:|---:|
| Training | 1 | 110 | 43 | 153 | 42.98% |
| Validation | 2 | 110 | 38 | 148 | 41.57% |
| Testing | 3 and 5 | 26 | 29 | 55 | 15.45% |
| **Total** | | **246** | **110** | **356** | **100.00%** |

**Sample data preview:** Aggregate class distribution, sequence-length distribution, feature quality, and dataset split visualizations were prepared in the preprocessing pipeline. Individual third-party sequence previews remain private.

![Dataset Split Distribution](images/dataset_split_distribution.png)

## 2. Training Progress

**Model Development**

An independent TensorFlow/Keras LSTM classifier was implemented, compiled, trained, and evaluated. Stage 4 passed all 10 readiness checks. Stage 5 passed all 14 verification checks, including checkpoint integrity, unchanged split and preprocessing, finite metrics, and complete held-out predictions.

| Parameter | Configuration |
|-----------|---------------|
| Input Shape | 64 timesteps × 7 features |
| LSTM Units | 64 |
| Dropout Rate | 0.3 |
| Dense Units | 32 (ReLU) |
| Output Layer | 1 unit (sigmoid) |
| Trainable Parameters | 20,545 (verified) |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Binary Cross-Entropy |
| Batch Size | 16 |
| Maximum Epochs | 50 |
| Completed Epochs | 13 |
| Best Epoch | 8 |
| Best Validation Loss | 0.5381 |
| Training Duration | 17.15 seconds |
| Early Stopping Patience | 5 epochs |
| Checkpoint Monitor | Validation loss |
| Classification Threshold | 0.5 |
| Random Seed | 42 |

Model checkpointing, early stopping, CSV logging, and termination on NaN loss were configured. Balanced class weights were used during training. Run `20261210T143232Z_3119ab43` selected epoch 8 on minimum validation loss and saved the verified checkpoint at `models/best_lstm.keras`.

**Baseline Evaluation**

The majority-class baseline predicts Valid (0) for all repetitions based on the 110 valid and 43 invalid training labels.

| Model | Accuracy | Precision (invalid) | Recall (invalid) | F1 (invalid) | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Majority-Class Baseline | 74.32% | 0.0000 | 0.0000 | 0.0000 | 0.4264 | 50.00% |
| LSTM | 77.70% | 1.0000 | 0.1316 | 0.2326 | 0.5511 | 56.58% |

**Training Curves (so far)**

Training completed after 13 epochs; the selected epoch was 8. The training and validation loss and accuracy figures were reported saved in the Stage 5 summary.

![Loss Curve](images/loss_curve.png)
![Accuracy Curve](images/accuracy_curve.png)

**Current Metrics (best epoch 8):**

| Metric | Train | Val |
|---|---:|---:|
| Loss | 0.5494 | 0.5381 |
| Accuracy | 79.74% | 77.70% |
| Precision (invalid) | 0.7308 | 1.0000 |
| Recall (invalid) | 0.4419 | 0.1316 |
| F1-score (invalid) | 0.5507 | 0.2326 |
| ROC-AUC | 0.8142 | 0.6795 |
| PR-AUC (Keras) | 0.6931 | 0.5306 |

Training F1 is calculated from the reported training precision and recall; validation F1 is from checkpoint evaluation. Training values are epoch-history metrics, not a separate evaluation of the reloaded checkpoint.

**Held-Out Test Evaluation**

| Model | Accuracy | Precision | Recall | F1-Score | Inference Time |
|---|---:|---:|---:|---:|---:|
| Majority-Class Baseline | 47.27% | 0.0000 | 0.0000 | 0.0000 | N/A |
| **Proposed LSTM** | **54.55%** | **0.5667** | **0.5862** | **0.5763** | 290.64 ms |

Precision, recall, and F1-score refer to Invalid (1). The LSTM additionally achieved macro F1 of 0.5430, balanced accuracy of 54.31%, ROC-AUC of 0.6645, average precision of 0.7872, and test loss of 0.6077. Baseline macro F1 was 0.3210 and balanced accuracy was 50.00%.

| Actual class | Baseline: predicted valid | Baseline: predicted invalid | LSTM: predicted valid | LSTM: predicted invalid |
|---|---:|---:|---:|---:|
| Valid (0) | 26 | 0 | 13 | 13 |
| Invalid (1) | 29 | 0 | 12 | 17 |

![Confusion Matrix](images/confusion_matrix.png)

![Baseline Comparison](images/baseline_comparison.png)

The LSTM improved test accuracy by 7.27 percentage points, correctly classifying 30 of 55 repetitions compared with 26 for the baseline. However, it missed 12 of 29 invalid repetitions and incorrectly classified 13 of 26 valid repetitions as invalid. Validation invalid-class recall was only 13.16%. Results indicate modest predictive performance and limited generalization; the held-out test set was not used for tuning.

**Inference Timing and Artifacts**

Model-only latency was measured using one preprocessed validation sequence (batch size 1), with 10 warm-up passes and 50 timed synchronous forward passes. Mean latency was 290.64 ms, median 273.12 ms, and 95th percentile 422.82 ms. TensorFlow 2.22.0 reported no visible GPUs during timing. These measurements exclude video decoding, pose estimation, preprocessing, and model loading; they are not end-to-end video inference times.

All 14 Stage 5 checks passed. Aggregate evaluation figures and the verified checkpoint were reported saved locally; verify the figures are present in the repository before submission. The model and private experimental artifacts remain excluded from public distribution. Independent video inference has not yet been performed.

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Restricted dataset license | Ongoing | Limit use to non-commercial local research under the applicable terms; acknowledge the source and exclude restricted or unapproved derived artifacts from publication |
| Annotation and sequence alignment discrepancies | Addressed | Retained only successfully matched repetitions; 15 documented invalid repetitions were not loaded rather than assigning uncertain labels |
| Constant and predominantly zero-valued features | Addressed | Removed bilateral shoulder and ankle displacement features; retained seven movement features |
| Variable sequence lengths | Resolved | Standardized each usable repetition to 64 timesteps through linear interpolation |
| Unreliable joint-angle observations | Addressed | Applied interpolation and minimum reliability checks; one additional repetition was excluded during preprocessing |
| Class imbalance | Addressed | Calculated balanced class weights using training labels only; no augmentation applied |
| Potential data leakage | Mitigated | Separated candidate source groups across training, validation and test; available leakage checks passed; normalization fitted only on training data |
| Participant identification | Limitation | Participant-independent evaluation could not be verified using the available metadata |
| Environment compatibility | Addressed | Environment setup and initial execution checks completed |
| Potential model overfitting | Mitigated, not eliminated | Dropout and early stopping used; best checkpoint selected at epoch 8; held-out generalization remains limited |
| Reduced training subset and class-distribution shift | Limitation | Retained the source-group split; actual training share is 42.98%; invalid class accounts for 28.10% of training and 52.73% of testing |
| Low invalid-class sensitivity and modest test performance | Observed limitation | Reported validation recall of 13.16%, test recall of 58.62%, and test accuracy of 54.55%; no test-driven tuning |
| Feature compatibility | Pending | Reproduce the retained MediaPipe feature definitions and apply the saved preprocessing configuration to independent video recordings |

## 4. Next Steps (Before Final Submission)
- [x] Verify environment and inspect original dataset files.
- [x] Implement leakage-aware preprocessing and save verified artifacts.
- [x] Implement and compile the independent LSTM; pass Stage 4 checks.
- [x] Establish the majority-class baseline and configure callbacks.
- [x] Train the LSTM and verify the best validation checkpoint.
- [x] Evaluate the LSTM and baseline on held-out data; generate evaluation figures.
- [x] Incorporate actual split counts, class weights, and Stage 5 experimental results into README.md and progress.md.
- [ ] Implement and verify compatible MediaPipe feature extraction and independent video inference (Stage 6).
- [ ] Generate authorized annotated video predictions and record the five-minute demonstration.
- [ ] Verify figure paths and complete the final README.md, progress.md, and GitHub submission using permitted files only.
