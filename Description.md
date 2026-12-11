# Description

Hate speech detection is usually treated as a text classification problem. In speech, however, *how* something is said (tone, prosody) carries as much information as *what* is said. This project classifies Turkish speech along two axes at the same time:

| Task | Classes |
|---|---|
| Tone of the speaker | aggressive, neutral, happy |
| Content of the sentence | hateful, neutral, positive |

The repository contains:

- **Audio code:** three classical machine learning baselines (RBF-SVM, Gaussian Naive Bayes, k-nearest neighbors) and three multi-task deep learning models (1D-CNN, BiGRU, BiLSTM) that predict tone and content jointly from Turkish speech recordings.
- **Text code:** a fine-tuned BERTurk model and a TF-IDF + linear SVM baseline for three-class content classification of the same sentences.
- **Data:** a 120-sentence Turkish text dataset, 360 newly recorded Turkish speech files and their label file.

All notebooks are stored **with their outputs**, so the reported results, classification reports and figures can be inspected without re-running them.

---

[[← Back to Home|Home]]
