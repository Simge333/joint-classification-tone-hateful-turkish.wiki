# Code Information

### Repository structure

```text
joint-classification-tone-hateful-turkish/
├── README.md
├── LICENSE
└── joint-classification-tone-hateful-turkish/
    ├── labels.csv
    ├── sesler.rar
    ├── yuzYirmitext.xlsx
    ├── SVM/svm2.ipynb
    ├── Naive Bayes/complementNB1.ipynb
    ├── KNN/knn.ipynb
    ├── CNN/CNN_deney1.ipynb … CNN_deney5.ipynb      ("deney" = "experiment")
    ├── GRU/GRU_deney1.ipynb … GRU_deney5.ipynb
    ├── LSTM/LSTM_deney1.ipynb … LSTM_deney5.ipynb
    └── TURKBERT.ipynb
```

### Notebooks

| Notebook | Model | Input | Output |
|---|---|---|---|
| `SVM/svm2.ipynb` | RBF-SVM with standardization, PCA (98% variance) and grid search over C ∈ {100, 300, 500}, γ ∈ {10⁻⁴, 10⁻³} | 651-dim handcrafted acoustic features | Tone and content classification reports, confusion matrices, ROC curves |
| `Naive Bayes/complementNB1.ipynb` | Two-stage Gaussian Naive Bayes (tone model, then content model using out-of-fold tone probabilities) with PCA, SMOTE/ADASYN oversampling and isotonic calibration | 422-dim acoustic features (425-dim for content) | Tone and content classification reports, confusion matrices |
| `KNN/knn.ipynb` | kNN, k ∈ {3, 5, 7, 9, 11} selected by 5-fold cross-validation | 18-dim prosodic vector | Tone and content classification reports, confusion matrices |
| `CNN/CNN_deney1–5.ipynb` | Multi-task 1D-CNN, five independent runs of identical code | Log-Mel spectrogram (250 × 128) + 18-dim prosodic vector | Tone and content results of each run |
| `GRU/GRU_deney1–5.ipynb` | Multi-task BiGRU, five runs | Same as CNN | Same as CNN |
| `LSTM/LSTM_deney1–5.ipynb` | Multi-task BiLSTM, five runs | Same as CNN | Same as CNN |
| `TURKBERT.ipynb` | BERTurk (`savasy/bert-base-turkish-sentiment-cased`) with stratified 5-fold cross-validation; TF-IDF + linear SVM baseline | Sentence text | Per-fold and mean accuracy and macro F1, averaged 5-fold confusion matrix |

The file name `complementNB1.ipynb` is historical; the model it contains is Gaussian Naive Bayes.

---

[[← Back to Home|Home]]
