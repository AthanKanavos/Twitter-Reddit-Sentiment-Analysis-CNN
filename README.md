# A Comparative Study of Sentiment Analysis on Twitter and Reddit Using Deep Learning Techniques

TensorFlow/Keras implementation of the convolutional neural network architecture presented in the paper:

**A Comparative Study of Sentiment Analysis on Twitter and Reddit Using Deep Learning Techniques**

This repository accompanies the associated publication and provides a practical implementation for multiclass sentiment analysis on Twitter and Reddit text.

## Task

Three-class sentiment classification:

- `negative`
- `neutral`
- `positive`

## Dataset

The paper uses the Kaggle **Twitter and Reddit Sentimental Analysis Dataset**:

```text
https://www.kaggle.com/datasets/cosmos98/twitter-and-reddit-sentimental-analysis-dataset
```

The publication reports approximately:

- 163,000 tweets
- 37,000 Reddit comments
- Sentiment labels:
  - `-1`: negative
  - `0`: neutral
  - `1`: positive

Supported CSV columns are detected automatically from common names such as:

- text columns: `text`, `clean_comment`, `comment`, `tweet`, `content`
- label columns: `sentiment`, `category`, `label`

## Proposed CNN Architecture

```text
Input: 1211 tokens
→ Embedding(vocabulary ≈ 49,957, dimension = 20)
→ Conv1D(32 filters, kernel size = 3, ReLU)
→ MaxPooling1D(pool size = 3)
→ Conv1D(64 filters, kernel size = 3, ReLU)
→ MaxPooling1D(pool size = 3)
→ Conv1D(128 filters, kernel size = 3, ReLU)
→ GlobalMaxPooling1D
→ Dense(3, Softmax)
```

The paper reports approximately 1,032,391 trainable parameters.

## Implementation Details

- Maximum sequence length: `1211`
- Maximum vocabulary size: `49,957`
- Embedding dimension: `20`
- Conv1D filters: `32 → 64 → 128`
- Kernel size: `3`
- Max-pooling size: `3`
- Optimizer: Adam
- Loss: Sparse categorical cross-entropy
- Default epochs: `5`
- Default batch size: `256`
- Early stopping
- Model checkpointing
- Learning-rate reduction
- Random seed: `42`

## Project Structure

```text
Twitter-Reddit-Sentiment-Analysis-CNN/
├── README.md
├── LICENSE
├── requirements.txt
├── train.py
├── evaluate.py
├── predict.py
├── .gitignore
├── outputs/
└── src/
    ├── __init__.py
    ├── data.py
    ├── models.py
    └── utils.py
```

## Installation

```bash
python -m venv .venv
pip install -r requirements.txt
```

## Training

```bash
python train.py \
  --twitter-csv "path/to/Twitter_Data.csv" \
  --reddit-csv "path/to/Reddit_Data.csv" \
  --batch-size 256 \
  --epochs 5
```

You may also train with one CSV:

```bash
python train.py \
  --csv-path "path/to/dataset.csv" \
  --batch-size 256 \
  --epochs 5
```

Batch sizes evaluated in the paper:

```text
128, 256, 512, 1024, 2048, 4096
```

## Evaluation

```bash
python evaluate.py \
  --csv-path "path/to/dataset.csv" \
  --model-path "outputs/best_model.keras" \
  --vectorizer-path "outputs/text_vectorizer.pkl"
```

## Prediction

```bash
python predict.py \
  --text "The service was excellent and I am very satisfied." \
  --model-path "outputs/best_model.keras" \
  --vectorizer-path "outputs/text_vectorizer.pkl"
```

## Published Result

The strongest reported result at 5 epochs is:

| Batch Size | Loss | Accuracy |
|---:|---:|---:|
| 256 | 0.1872 | 94.93% |

Results may vary depending on preprocessing, data split, software environment, random initialization, and hardware.

## Citation

If you use this implementation in your research, please cite the original paper.

```bibtex
@inproceedings{DBLP:conf/icacs2/PapadimitriouKM24,
  author       = {Orestis Papadimitriou and
                  Athanasios Kanavos and
                  Manolis Maragoudakis and
                  Vassilis C. Gerogiannis},
  title        = {A Comparative Study of Sentiment Analysis on Twitter and Reddit Using
                  Deep Learning Techniques},
  booktitle    = {Proceedings of the 2024 8th International Conference on Algorithms,
                  Computing and Systems, {ICACS} 2024, Hong Kong, SAR, China, October
                  11-13, 2024},
  pages        = {50--55},
  publisher    = {{ACM}},
  year         = {2024},
  url          = {https://doi.org/10.1145/3708597.3708605},
  doi          = {10.1145/3708597.3708605},
  timestamp    = {Thu, 21 May 2026 17:36:28 +0200},
  biburl       = {https://dblp.org/rec/conf/icacs2/PapadimitriouKM24.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}
```

## License

This project is released under the MIT License.
