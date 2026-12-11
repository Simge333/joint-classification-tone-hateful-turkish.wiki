# Code Information

All experiments are Jupyter notebooks written for Google Colab. Each notebook is **self-contained**: it loads the data, extracts features, creates the train/test split, trains and evaluates the model(s) and draws the figures. No code is shared between notebooks, and the notebooks are stored with their outputs, so the printed results can be inspected without re-running them.

**On this page:** [Repository layout](#repository-layout) · [Conventions shared by all audio notebooks](#conventions-shared-by-all-audio-notebooks) · [SVM](#svmsvm2ipynb-rbf-svm) · [Gaussian Naive Bayes](#naive-bayescomplementnb1ipynb-two-stage-gaussian-naive-bayes) · [kNN](#knnknnipynb-k-nearest-neighbors) · [CNN / GRU / LSTM](#cnn-gru-lstm-multi-task-deep-models) · [TURKBERT](#turkbertipynb-text-models) · [Files created by the notebooks](#files-created-by-the-notebooks) · [Reusing the trained models](#reusing-the-trained-models)

---

## Repository layout

```text
joint-classification-tone-hateful-turkish/
├── README.md                       short overview
├── LICENSE                         MIT License (code)
├── requirements.txt                Python dependencies
└── joint-classification-tone-hateful-turkish/
    ├── labels.csv                  speech metadata (360 rows)
    ├── sesler.rar                  360 WAV recordings
    ├── yuzYirmitext.xlsx           120-sentence text dataset
    ├── SVM/svm2.ipynb
    ├── Naive Bayes/complementNB1.ipynb
    ├── KNN/knn.ipynb
    ├── CNN/CNN_deney1.ipynb … CNN_deney5.ipynb
    ├── GRU/GRU_deney1.ipynb … GRU_deney5.ipynb
    ├── LSTM/LSTM_deney1.ipynb … LSTM_deney5.ipynb
    └── TURKBERT.ipynb
```

| Notebook | Task | Cells | Lines of code | Libraries | Runtime |
|---|---|---|---|---|---|
| `SVM/svm2.ipynb` | Tone and content, separate models | 2 | ≈ 330 | librosa, scikit-learn | CPU |
| `Naive Bayes/complementNB1.ipynb` | Tone, then content (two-stage) | 2 | ≈ 430 | librosa, scikit-learn, imbalanced-learn | CPU |
| `KNN/knn.ipynb` | Tone and content, separate models | 3 | ≈ 160 | librosa, scikit-learn | CPU |
| `CNN/`, `GRU/`, `LSTM/` → `*_deney1–5.ipynb` | Tone and content jointly (multi-task) | 3 | ≈ 670 | librosa, TensorFlow/Keras, scikit-learn | GPU recommended |
| `TURKBERT.ipynb` | Content from text | 30 | ≈ 390 | transformers, torch, scikit-learn | GPU recommended |

Naming: "deney" means "experiment"; `CNN_deney1` … `CNN_deney5` are five independent runs of **identical code**. The file name `complementNB1.ipynb` is historical: `ComplementNB` is imported, but the model that is trained is **Gaussian** Naive Bayes. Comments and printed messages are partly in Turkish; English translations of the section titles are given below.

---

## Conventions shared by all audio notebooks

| Item | Value in every audio notebook |
|---|---|
| First cell | `from google.colab import drive` and `drive.mount('/content/drive')`; delete these lines when running locally |
| Path variables | `CSV_PATH` (path to `labels.csv`) and `AUDIO_DIR` (folder with the WAV files). They point to the authors' Drive folder `/content/drive/MyDrive/HateSpeechProject/...` and must be changed |
| Audio loading | `librosa.load(path, sr=22050)` (mono) |
| Labels | `LabelEncoder` per task; classes are sorted alphabetically: tone `aggresive, happy, neutral`; content `hateful, neutral, positive` |
| Train/test split | `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` with `groups = sentence_id` → 288 train / 72 test; identical in all audio notebooks |
| Missing files | Rows of `labels.csv` whose WAV file is not found are skipped; the number of files found is printed, so check that it is 360 |
| Warnings | `warnings.filterwarnings("ignore")` is set, so library warnings are not shown |

---

## `SVM/svm2.ipynb`: RBF-SVM

**Cells:** cell 1 mounts Drive; cell 2 contains all code and runs `train(CSV_PATH, AUDIO_DIR)`.

| Section in the notebook | Function | Input → output |
|---|---|---|
| FEATURE EXTRACTION | `extract_features(y, sr)` | waveform → 651-dim `float32` vector (silence trimmed with top_db = 20, amplitude normalized; composition on [[Methodology]]); returns `None` on error |
| GÖRSELLEŞTİRME (visualization) | `plot_confusion_matrix(y_true, y_pred, class_names, title, filename)` | → PNG heatmap (150 dpi) |
| | `plot_roc_curve(y_true, y_prob, class_names, title, filename)` | → one-vs-rest ROC curves with AUC (150 dpi) |
| DATASET | `load_data(csv_path, audio_dir)` | → `X`, tone labels, content labels, `sentence_id` array |
| MODEL | `build_svm()` | → `GridSearchCV(Pipeline[StandardScaler, PCA(0.98), SVC(rbf, probability=True)], C ∈ {100, 300, 500}, γ ∈ {1e-4, 1e-3}, cv=5, scoring="accuracy")` |
| TRAIN | `train(csv_path, audio_dir)` | split → tone model → content model → reports, figures and saved models |

**Execution flow:** load all 360 files → split → fit a grid search for tone → evaluate on the 72 test recordings → same for content → save.

**Console output:** total number of samples and feature size (651), train/test sizes, `Tone acc` and `Content acc`, and a `classification_report` for each task.

**Files created:** `svm_tone.pkl`, `svm_content.pkl` (best pipelines), `le_tone.pkl`, `le_content.pkl` (label encoders), `confusion_matrix_tone.png`, `confusion_matrix_content.png`, `roc_curve_tone.png`, `roc_curve_content.png`.

---

## `Naive Bayes/complementNB1.ipynb`: two-stage Gaussian Naive Bayes

**Cells:** cell 1 mounts Drive; cell 2 contains all code and runs `train(CSV_PATH, AUDIO_DIR)`.

| Section in the notebook | Function | Input → output |
|---|---|---|
| 1. Öznitelik çıkarımı (feature extraction) | `extract_features(y, sr)` | waveform → 422-dim vector including F0 statistics from pYIN (C2–C7) |
| 2. Veri hazırlama (data preparation) | `prepare_dataset(csv_path, audio_dir)` | → `X`, tone labels, content labels, `sentence_id`; prints files found / processed / feature size |
| 3. Oversampling | `oversample(X, y, label)` | ADASYN (`random_state=42`, k = min(5, smallest class − 1)); falls back to SMOTE if ADASYN fails; skipped if a class has < 2 samples or imbalanced-learn is missing |
| 4. NB modeli kurma (model building) | `build_model(X_train, y_train, label)` | `Pipeline[VarianceThreshold(1e-5), StandardScaler, PCA, SelectKBest(mutual_info, k="all"), GaussianNB]`; grid over PCA variance {0.85, 0.92, 0.97} × `var_smoothing` logspace(−11, −1, 13); `StratifiedKFold`, `scoring="balanced_accuracy"`; then `CalibratedClassifierCV` (isotonic for ≥ 150 samples, otherwise sigmoid) |
| 5. Cümle bazlı oylama (sentence voting) | `sentence_voting(y_pred, sent_ids_test, n_classes)` | majority vote over the test recordings that share a `sentence_id` |
| 6. Görselleştirme (plots) | `plot_results(...)` | confusion matrix and ROC curves |
| 7. Ana eğitim (main training) | `train(csv_path, audio_dir)` | stages 1–3 below; saves the bundle |
| 8. Tahmin (prediction) | `predict_audio(audio_path, bundle_path)` | one WAV file → `(tone_label, content_label)` |

**Execution flow:**

1. **Stage 1 – tone:** oversample the 288 training recordings → `build_model` → predict the 72 test recordings.
2. **Stage 2 – content:** out-of-fold tone probabilities are computed on the training data with a 5-fold `StratifiedKFold` (a new tone model per fold, to avoid leakage); for the test data the stage-1 tone model is used. The 3 probabilities are appended to the 422 features (→ 425), the data are oversampled and the content model is built.
3. **Stage 3 – sentence voting:** the content predictions are additionally reported after majority voting; this result is shown separately because it uses the grouping of the test recordings.

**Console output:** oversampling sizes (e.g. `ADASYN: 288 → 288`, `SMOTE: 288 → 297`), best CV score with the chosen PCA variance and smoothing, calibration method, balanced accuracy and `classification_report` for tone, content and voted content, and a final summary.

**Files created:** `nb_toneaware_bundle.pkl` (dictionary with `tone_model`, `cont_model`, `le_tone`, `le_content`) and the figures.

---

## `KNN/knn.ipynb`: k-nearest neighbors

**Cells:** cell 1 mounts Drive; cell 2 is a title; cell 3 contains all code and runs `train_and_evaluate(CSV_PATH, AUDIO_DIR)`.

| Section in the notebook | Function | Input → output |
|---|---|---|
| 1. Özellik çıkarımı (feature extraction) | `extract_prosodic_features(y, sr)` | waveform → 18-dim vector: RMS mean/std, ZCR mean/std, tempo, 13 MFCC means (no trimming or normalization) |
| 2. Veri hazırlama (data preparation) | `prepare_knn_dataset(csv_path, audio_dir)` | → `X`, tone labels, content labels, `sentence_id`; prints the number of files found and used |
| 3. Görselleştirme (plots) | `plot_results(y_true, y_pred, y_score, classes, title_suffix)` | confusion matrix and ROC curves |
| 4. Eğitim ve sonuçlandırma (training and evaluation) | `train_and_evaluate(csv_path, audio_dir)` | split → `StandardScaler` (fit on train) → `GridSearchCV(KNeighborsClassifier, k ∈ {3, 5, 7, 9, 11}, cv=5)` for tone and for content → reports and plots |

**Console output:** dataset statistics, train/test sizes, `TON RAPORU` (tone report) and `İÇERİK RAPORU` (content report).

---

## `CNN/`, `GRU/`, `LSTM/`: multi-task deep models

The 15 notebooks share the same structure. Only `build_model_for_heavy_aug` (architecture), the learning rate and the batch size differ between the three folders (see [[Methodology]]).

**Cells:**

| Cell | Content |
|---|---|
| 1 | Mount Google Drive |
| 2 | **Training:** all functions below, then `model, scaler, tone_enc, content_enc, history = train_with_heavy_augmentation(CSV_PATH, AUDIO_DIR)` |
| 3 | **Visualization only (no training):** loads the saved model and encoders, rebuilds the same test split and draws the figures |

**Functions in cell 2:**

| Section in the notebook | Function | Input → output |
|---|---|---|
| 1. Augmentation fonksiyonları | `add_noise(y, noise_factor)` | adds Gaussian white noise scaled by `noise_factor` |
| | `shift_pitch(y, sr, n_steps)` | `librosa.effects.pitch_shift` by `n_steps` semitones (returns the original signal if shifting fails) |
| | `augment_audio_11x(y, sr)` | → list of 11 waveforms: original, noise 0.002/0.004/0.006/0.008/0.010, pitch −3/−2/−1/+1/+2 |
| 2. Özellik çıkarımı (features) | `extract_features_single(y, sr, max_len=250)` | → log-Mel spectrogram (250 × 128) and 18-dim prosodic vector |
| 3. Veri hazırlama (data, no augmentation) | `prepare_base_dataset(csv_path, audio_dir)` | → features of the 360 original recordings, labels, `sentence_id`, data frame; files shorter than 0.5 s would be skipped (none in this dataset) |
| 4. Augmentation only on train | `apply_augmentation_to_train(df, train_file_indices, audio_dir)` | reloads each training file and returns the features of its 10 augmented versions (288 × 10 = 2,880) |
| 5. Model | `build_model_for_heavy_aug(n_tone, n_content)` | → compiled Keras model with inputs `mel` (250 × 128) and `prosodic` (18) and outputs `tone`, `content` |
| 6. Eğitim (training) | `train_with_heavy_augmentation(csv_path, audio_dir)` | full pipeline below; returns `model, scaler, tone_enc, content_enc, history` |

**Execution flow of `train_with_heavy_augmentation`:**

1. Load the 360 original recordings and encode the labels.
2. Split by `sentence_id` (288 / 72) **before** augmentation.
3. Augment only the training files: 288 originals + 2,880 augmented = **3,168** training samples; the 72 test recordings stay original.
4. Fit `StandardScaler` on the training prosodic vectors and apply it to both partitions.
5. Build the model and print its summary.
6. Train for up to 200 epochs with `EarlyStopping` and `ReduceLROnPlateau` (both monitor `val_content_accuracy`; the 72 test recordings are passed as `validation_data`).
7. Evaluate on the test recordings: `Tone Accuracy` and `Content Accuracy`, then a `classification_report` and a text confusion matrix for each task.
8. Save the model and the preprocessing objects.

**Functions in cell 3:** `extract_features_single` (same as in cell 2), `load_test_data()` (features of all 360 recordings), and `plot_confusion_matrix_and_roc(y_true, y_pred_probs, class_names, task_name)`, which draws a normalized confusion matrix above the one-vs-rest ROC curves and saves it at 600 dpi.

**Files created:** `hakaret_10x_aug.keras` (trained model; "hakaret" = "insult"), `scaler_10x.pkl`, `tone_enc_10x.pkl`, `content_enc_10x.pkl` (cell 2); `tone_confusion_matrix_and_roc.png`, `content_confusion_matrix_and_roc.png` (cell 3). The file names are the same in every notebook, so running several notebooks in the same folder overwrites them.

---

## `TURKBERT.ipynb`: text models

| Cells | Purpose | Notes |
|---|---|---|
| 1–2 | Installation | `pip install emoji`; cell 2 uninstalls `torchvision` and upgrades `transformers` and `accelerate` (see [[Troubleshooting]]) |
| 3 | Imports | `transformers` (`AutoTokenizer`, `AutoModelForSequenceClassification`, `Trainer`, `TrainingArguments`), `torch`, scikit-learn |
| 4 | `clean_text(text)` | lower-casing, emoji → text, removal of URLs, mentions, hashtags and non-letter characters |
| 5 | Data loading | reads the sentences and applies `clean_text`; replace the path with `pd.read_excel("yuzYirmitext.xlsx")` |
| 6 | Tokenizer | `MODEL_NAME = "savasy/bert-base-turkish-sentiment-cased"` |
| 7 | `TextDataset` | PyTorch `Dataset`; tokenization with padding and truncation to 128 tokens |
| 8 | `compute_metrics(pred)` | accuracy and macro F1 for the `Trainer` |
| 10–11 | Earlier versions of the cross-validation loop | commented out; not executed |
| **12** | **5-fold cross-validation (used for the paper)** | `StratifiedKFold(5, shuffle=True, random_state=42)`; per fold: new model from the checkpoint (`num_labels=3`, `ignore_mismatched_sizes=True`), `TrainingArguments(lr=2e-5, batch 8, 3 epochs, save_strategy="no")`, `trainer.train()`, prediction on the held-out fold, accuracy, macro F1 and confusion matrix added to `cm_sum` |
| 13 | Final results | accuracy and macro F1 of each fold, mean ± SD |
| 14–15 | Additional diagnostic cells | use the trainer of the **last** fold only; skip them, because cell 15 overwrites `cm_sum` from cell 12 |
| 16–17 | Averaged confusion matrix | `cm_avg = cm_sum / 5`; prints the accuracy computed from the matrix next to the mean fold accuracy (they must be equal) and draws the heatmap |
| 20 | TF-IDF + linear SVM baseline | `TfidfVectorizer(ngram_range=(1, 2), max_features=10000)` + `LinearSVC`, 5-fold `cross_val_score` for accuracy and macro F1 |
| 22 | LaTeX table | draft table for the manuscript; not needed for the results |
| 24–30 | Saving and demo | saves the last-fold model to `sentiment_model/`, defines `predict_sentiment(text)` and predicts example sentences |

Cell numbers count all cells from 1, including markdown cells.

---

## Files created by the notebooks

| File | Created by | Content |
|---|---|---|
| `svm_tone.pkl`, `svm_content.pkl` | SVM | fitted scikit-learn pipelines (scaler + PCA + SVC) |
| `le_tone.pkl`, `le_content.pkl` | SVM | label encoders |
| `nb_toneaware_bundle.pkl` | Gaussian NB | both calibrated models and both label encoders |
| `hakaret_10x_aug.keras` | CNN / GRU / LSTM | trained multi-task Keras model |
| `scaler_10x.pkl`, `tone_enc_10x.pkl`, `content_enc_10x.pkl` | CNN / GRU / LSTM | prosodic `StandardScaler` and label encoders |
| `sentiment_model/` | TURKBERT | fine-tuned BERTurk model (last fold) and tokenizer |
| `*.png` | all | confusion matrices and ROC curves |

These files are **not** part of the repository; they are created in the working directory when a notebook is run.

---

## Reusing the trained models

Run the corresponding notebook first, so that the functions and saved files exist in the session.

```python
# Gaussian Naive Bayes: tone and content of a new recording
tone, content = predict_audio("my_recording.wav", bundle_path="nb_toneaware_bundle.pkl")

# SVM: the saved pipelines expect the 651-dim features of svm2.ipynb
import joblib, librosa
svm_tone, le_tone = joblib.load("svm_tone.pkl"), joblib.load("le_tone.pkl")
y, sr = librosa.load("my_recording.wav", sr=22050)
print(le_tone.inverse_transform(svm_tone.predict([extract_features(y, sr)])))

# Deep models: the Keras model expects a (250, 128) spectrogram and the scaled 18-dim prosodic vector
import pickle, numpy as np
from tensorflow.keras.models import load_model
model  = load_model("hakaret_10x_aug.keras")
scaler = pickle.load(open("scaler_10x.pkl", "rb"))
tone_enc, content_enc = pickle.load(open("tone_enc_10x.pkl", "rb")), pickle.load(open("content_enc_10x.pkl", "rb"))
mel, pros = extract_features_single(y, sr)
p_tone, p_content = model.predict([mel[None], scaler.transform(pros[None])], verbose=0)
print(tone_enc.classes_[p_tone.argmax()], content_enc.classes_[p_content.argmax()])
```

For BERTurk, use `predict_sentiment(text)` from the last cells of `TURKBERT.ipynb`.
