# Usage Instructions

### Step 1: Download the repository and extract the recordings

```bash
git clone https://github.com/Simge333/joint-classification-tone-hateful-turkish.git
cd joint-classification-tone-hateful-turkish/joint-classification-tone-hateful-turkish
unrar x sesler.rar        # or use 7-Zip / WinRAR; this creates the folder sesler/
```

### Step 2: Set the data paths

Each audio notebook defines two paths in its first code cell. Set them to the location of the data:

```python
CSV_PATH  = "labels.csv"   # path to labels.csv
AUDIO_DIR = "sesler"       # folder with the extracted WAV files
```

- **Google Colab:** upload the inner `joint-classification-tone-hateful-turkish/` folder (including the extracted `sesler/` folder) to Google Drive, keep the line `drive.mount('/content/drive')` and set the paths, for example `CSV_PATH = "/content/drive/MyDrive/joint-classification-tone-hateful-turkish/labels.csv"`.
- **Local computer:** delete the `drive.mount(...)` line and use the relative paths shown above.

### Step 3: Run the audio models

| Models | Notebooks to run | Result |
|---|---|---|
| Classical baselines | `SVM/svm2.ipynb`, `Naive Bayes/complementNB1.ipynb`, `KNN/knn.ipynb` | Tone and content results on the 72 test recordings |
| Deep learning models | `CNN_deney1` to `CNN_deney5`, `GRU_deney1` to `GRU_deney5`, `LSTM_deney1` to `LSTM_deney5` | Tone and content results of one run per notebook; the mean ± SD over the five runs is reported in the paper |

Run every notebook from top to bottom (in Colab: *Runtime → Run all*).

### Step 4: Run the text models

1. Open `TURKBERT.ipynb` and select a GPU runtime.
2. In the data-loading cell, load the text dataset with `df = pd.read_excel("yuzYirmitext.xlsx")`.
3. Run all cells. The notebook prints the accuracy and macro F1 of each fold, their mean ± SD, the averaged 5-fold confusion matrix and the TF-IDF + linear SVM baseline results.

### Notes on reproducibility

- The train/test split is fixed (`GroupShuffleSplit`, `random_state=42`) and identical in all audio notebooks.
- Data augmentation, weight initialization and mini-batch order are random, so each deep-learning run gives slightly different results; for this reason every architecture was run five times.
- BERTurk fine-tuning on a GPU is not fully deterministic, so a re-run can change the fold accuracies slightly.

---

[[← Back to Home|Home]]
