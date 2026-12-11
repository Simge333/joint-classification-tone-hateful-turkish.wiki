# Methodology

### 1. Audio preprocessing and features

1. Every recording is loaded as mono audio at 22,050 Hz.
2. **Log-Mel spectrogram** (deep learning models): 128 Mel bands (maximum frequency 8,000 Hz), converted to decibels and padded or truncated to 250 frames, which gives a 250 × 128 input.
3. **18-dim prosodic vector** (deep learning models and kNN): mean of 13 MFCCs, mean and standard deviation of RMS energy, mean and standard deviation of the zero-crossing rate, and tempo; standardized with statistics of the training split only.
4. **Handcrafted acoustic features** for SVM (651-dim) and Gaussian Naive Bayes (422-dim): MFCC and delta statistics, spectral, chroma and Mel-spectrogram statistics; Gaussian Naive Bayes also uses fundamental frequency (F0) statistics.

### 2. Text preprocessing

Lower-casing, conversion of emojis to text, and removal of URLs, mentions, hashtags and non-letter characters.

### 3. Data split and augmentation

1. The 360 recordings are split into 288 training and 72 test recordings with `GroupShuffleSplit(test_size=0.2, random_state=42)`, grouped by `sentence_id`.
2. For the deep learning models only, every training recording receives 10 augmented copies: 5 with white noise (noise factor 0.002–0.010) and 5 with pitch shifting (−3, −2, −1, +1, +2 semitones). This gives 3,168 training samples. The test recordings are never augmented.
3. The classical models are trained on the 288 original training recordings.

### 4. Models and training

| Model | Settings |
|---|---|
| Multi-task deep models | A 1D-CNN (64, 128, 256 filters, global average pooling) or a three-layer BiGRU/BiLSTM (128, 64, 32 units) encodes the Mel-spectrogram; the prosodic vector passes through a 32-unit dense layer; both are concatenated, passed through shared dense layers (256, 128 units) and split into two softmax heads for tone and content |
| Loss | Weighted sparse categorical cross-entropy (tone 0.1, content 0.9) |
| Optimizer | Adam; learning rate 5 × 10⁻⁴ (CNN, BiLSTM) or 10⁻³ (BiGRU); batch size 64 (CNN) or 32 (BiGRU, BiLSTM) |
| Training control | Up to 200 epochs, early stopping (patience 30, best weights restored), ReduceLROnPlateau (factor 0.5, patience 15) |
| Repetitions | Five runs per deep architecture on the same split; mean ± SD reported |
| BERTurk | Classification head re-initialized for three classes; stratified 5-fold cross-validation; learning rate 2 × 10⁻⁵, batch size 8, 3 epochs, maximum sequence length 128 |
| TF-IDF baseline | Unigrams and bigrams (up to 10,000 features) with a linear SVM; 5-fold cross-validation |

### 5. Evaluation

- Audio models: accuracy, per-class precision, recall and F1, macro F1 and confusion matrices on the 72 test recordings.
- Text models: mean ± SD of accuracy and macro F1 over the five folds, and the averaged 5-fold confusion matrix.

### 6. Results reported in the manuscript

| Audio model (72 test recordings) | Tone accuracy (%) | Content accuracy (%) |
|---|---|---|
| RBF-SVM | 88.89 | 61.11 |
| Gaussian Naive Bayes | 83.33 | 55.56 |
| kNN | 79.17 | 58.33 |
| 1D-CNN (5 runs) | 75.00 ± 7.54 | 63.33 ± 5.25 |
| BiGRU (5 runs) | 75.28 ± 11.60 | 55.83 ± 2.48 |
| BiLSTM (5 runs) | 66.11 ± 10.79 | 54.17 ± 3.26 |

*Note:* The values for 1D-CNN, BiGRU and BiLSTM are the **mean ± standard deviation over five independent training runs** (one run per notebook, `*_deney1` to `*_deney5`), all evaluated on the same 72 test recordings. The values for RBF-SVM, Gaussian Naive Bayes and kNN come from a single run of each notebook. The confusion matrices shown in the deep-learning notebooks belong to the individual run of that notebook.

| Text model (120 sentences, 5-fold CV) | Accuracy (%) | Macro F1 |
|---|---|---|
| BERTurk | 78.3 ± 6.1 | 0.766 ± 0.077 |
| TF-IDF + linear SVM | 60.0 | 0.578 |

*Note:* The BERTurk values are the **mean ± standard deviation over the five cross-validation folds**; the TF-IDF + linear SVM values are the mean over the same number of folds.

### 7. Limitations

- The dataset is small (360 recordings from 5 speakers) and consists of read speech recorded in a controlled setting.
- For the deep learning models no separate validation set was used: the test partition also served as the monitoring set for early stopping and learning-rate scheduling, so their accuracies may be slightly optimistic.
- The split groups recordings by speaker–sentence pair; the same sentence text read by a different speaker can occur in both partitions.

---

[[← Back to Home|Home]]
