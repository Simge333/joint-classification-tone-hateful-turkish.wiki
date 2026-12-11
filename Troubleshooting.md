# Troubleshooting

| Problem | Cause | Solution |
|---|---|---|
| `FileNotFoundError` for `labels.csv` or a WAV file | The notebook still points to the authors' Google Drive folder | Set `CSV_PATH` and `AUDIO_DIR` in the first cell to your own paths (see [Usage Instructions](Usage-Instructions)) |
| "0 files found" / fewer than 360 files | `sesler.rar` not extracted, or extracted into a nested folder | Extract the archive and point `AUDIO_DIR` to the folder that directly contains the WAV files |
| File names with broken Turkish characters | The archive tool does not support UTF-8 names | Use 7-Zip, WinRAR or `unrar` |
| `ModuleNotFoundError: No module named 'google.colab'` | Running locally | Delete the `from google.colab import drive` and `drive.mount(...)` lines |
| `UnicodeDecodeError` when loading the text data | `pd.read_csv` used on the Excel file | Use `pd.read_excel("yuzYirmitext.xlsx")` (requires `openpyxl`) |
| `RuntimeError: operator torchvision::nms does not exist` in `TURKBERT.ipynb` | `torch` was upgraded with `pip install -U torch`, so it no longer matches the pre-installed `torchvision` | *Runtime → Disconnect and delete runtime*, then install only `emoji` (`!pip install -q emoji`) |
| `FutureWarning: tokenizer is deprecated … use processing_class` | Newer `transformers` versions | Warning only; optionally replace `tokenizer=tokenizer` with `processing_class=tokenizer` in `Trainer(...)` |
| `FutureWarning` about `librosa.beat.tempo` | Function moved to `librosa.feature.tempo` in librosa 0.10 | Warning only; keep librosa < 1.0 or replace the call with `librosa.feature.tempo` |
| Training of the deep models or BERTurk is very slow | Running on CPU | Use a GPU runtime (*Runtime → Change runtime type → GPU* in Colab) |
| Results differ slightly from the paper | Random augmentation, weight initialization and GPU non-determinism | Expected; compare the mean over five runs (deep models) or five folds (BERTurk) with the reported mean ± SD (see [[Results]]) |
| Label error with tone `aggressive` | The label file uses the spelling `aggresive` | Keep the spelling of `labels.csv` unchanged |

Other questions: please open an issue on GitHub (*Issues → New issue*).
