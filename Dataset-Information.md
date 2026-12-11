# Dataset Information

The study uses two third-party text sources and one newly collected speech dataset. All data files are in the folder `joint-classification-tone-hateful-turkish/`.

| File | Content | Size |
|---|---|---|
| `yuzYirmitext.xlsx` | Text dataset ("yüz yirmi" = "one hundred twenty") | 120 sentences |
| `sesler.rar` | Speech recordings in WAV format ("sesler" = "recordings") | 360 files |
| `labels.csv` | Tone and content labels of the speech recordings | 360 rows |

### 1. Turkish Offensive Language Dataset (third-party source)

| Item | Information |
|---|---|
| Original publication | Tanyel, T., Alkurdi, B., & Ayvaz, S. (2022). Linguistic-based data augmentation approach for offensive language detection. *7th International Conference on Computer Science and Engineering (UBMK)*, 1–6. |
| DOI | https://doi.org/10.1109/UBMK55850.2022.9919562 |
| Data repository | https://github.com/toygarr/lingda |
| Use in this study | Hateful and neutral sentences were selected from this corpus and re-annotated into the target categories. |

### 2. Çiçeksepeti.com customer reviews (third-party source)

| Item | Information |
|---|---|
| Source | Customer reviews on the Turkish e-commerce platform çiçeksepeti.com (https://www.ciceksepeti.com) |
| Collection method | Positive customer reviews were manually selected from publicly accessible product review pages. |
| Use in this study | Positive sentences that balance the three content classes, because the offensive language corpus contains few positive expressions. |

### 3. Text dataset: `yuzYirmitext.xlsx`

120 Turkish sentences, 40 per class (hateful, neutral, positive).

| Column | Type | Description |
|---|---|---|
| `text` | string | Turkish sentence |
| `label` | integer | `0` = neutral, `1` = hateful, `2` = positive |
| `kategori` | integer | Sentence index (1–120) |

### 4. Newly collected speech dataset: `sesler.rar` and `labels.csv`

| Item | Information |
|---|---|
| Speakers | 5 adult volunteers, native speakers of Turkish |
| Sentences | 24 per speaker (8 hateful, 8 neutral, 8 positive), taken from the text dataset |
| Tones | Each sentence read in 3 tones: aggressive, neutral, happy |
| Total recordings | 360 WAV files (5 speakers × 24 sentences × 3 tones) |
| Class balance | 40 recordings for each of the 9 content–tone combinations |
| Processing | Loaded as mono audio and resampled to 22,050 Hz with librosa |
| Annotation | Tone and content labels validated by three independent annotators |
| Ethics approval | Çanakkale Onsekiz Mart University, Ethics Committee for Science and Engineering Sciences, approval number 2025-YÖNP-0007 |
| Consent | Recordings were collected with the informed consent of all volunteers |

Columns of `labels.csv` (one row per recording):

| Column | Type | Description |
|---|---|---|
| `name` | string | WAV file name inside `sesler.rar` |
| `content` | string | Content label: `hateful`, `neutral`, `positive` |
| `tone` | string | Tone label: `aggresive`, `neutral`, `happy` (the spelling `aggresive` is used in the file) |
| `sentence_id` | integer | Identifier of a speaker–sentence pair; its three tonal renditions share the same ID and are always placed in the same train/test partition |

### How to load the data

```python
import pandas as pd
import librosa

labels = pd.read_csv("labels.csv")             # 360 rows: name, content, tone, sentence_id
text   = pd.read_excel("yuzYirmitext.xlsx")    # 120 rows: text, label, kategori

row = labels.iloc[0]
signal, sr = librosa.load(f"sesler/{row['name']}", sr=22050, mono=True)
print(row["content"], row["tone"], signal.shape, sr)
```

---

[[← Back to Home|Home]]
