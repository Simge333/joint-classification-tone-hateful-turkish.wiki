# Requirements

- Python ≥ 3.10 (the experiments were run with Python 3.12 on Google Colab)
- A GPU is recommended for the deep learning models and BERTurk

| Library | Version | Used for |
|---|---|---|
| numpy | ≥ 1.26 | Numerical operations |
| pandas | 2.2.2 | Data handling |
| scikit-learn | 1.6.1 | Classical models, PCA, grid search, data split, metrics |
| imbalanced-learn | ≥ 0.12 | SMOTE and ADASYN oversampling |
| librosa | ≥ 0.10 | Audio loading, Mel-spectrograms, MFCC, pitch shifting |
| tensorflow (Keras) | ≥ 2.15 | 1D-CNN, BiGRU and BiLSTM models |
| torch | 2.9.0 | BERTurk backend |
| transformers | ≥ 4.46 | BERTurk fine-tuning |
| emoji | 2.15.0 | Text cleaning |
| openpyxl | ≥ 3.1 | Reading the Excel text dataset |
| matplotlib | ≥ 3.7 | Figures |
| seaborn | ≥ 0.13 | Confusion matrix heatmaps |
| joblib | ≥ 1.3 | Saving models |

Installation:

```bash
pip install "numpy>=1.26" "pandas==2.2.2" "scikit-learn==1.6.1" "imbalanced-learn>=0.12" "librosa>=0.10" "tensorflow>=2.15" "torch==2.9.0" "transformers>=4.46" "emoji==2.15.0" "openpyxl>=3.1" "matplotlib>=3.7" "seaborn>=0.13" "joblib>=1.3"
```

On Google Colab all libraries except `emoji` are already installed; run `!pip install -q emoji` before `TURKBERT.ipynb`.

---

[[← Back to Home|Home]]
