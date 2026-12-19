# Pet Classification Model Using CNN (`CEP1_Pet_Classification_Model`)

[![Framework](https://img.shields.io/badge/Framework-TensorFlow%20%2F%20Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Methodology](https://img.shields.io/badge/Methodology-CRISP--DM%20%26%20TDSP-0078D4)](https://learn.microsoft.com/en-us/azure/architecture/data-science-process/)
[![Task](https://img.shields.io/badge/Task-Binary%20Image%20Classification-2E7D32)]()

End-to-end TensorFlow Convolutional Neural Network (CNN) project for classifying pet photographs into **Cats** and **Dogs** under **CRISP-DM** and **Microsoft TDSP** standards. The notebook implements the exact scoped architecture, audits image integrity across variable dimensions and lighting conditions, and benchmarks test loss and accuracy across **100, 200, and 300 training iterations**.

---

## Project Overview & Scope

* **Objective:** Train a CNN in TensorFlow to classify unseen pet images into `cats` and `dogs` and report evaluation loss and accuracy on the test split.
* **Data Characteristics:** Variable aspect ratios and resolutions, mixed indoor/outdoor lighting, and RGB color channels verified with zero corrupt files prior to batching.
* **Evaluation Protocol:** Run training and evaluation for **100**, **200**, and **300 iterations** (batch size `32`, `128x128` RGB resize, `[0, 1]` rescaling) and log final test loss and accuracy.

### Dataset Summary

| Split | Cats | Dogs | Total | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Train** | 709 | 765 | 1,474 | Slight dog majority (~51.9% dogs, ~48.1% cats); 0 corrupt files |
| **Test** | 210 | 210 | 420 | Balanced 50/50 evaluation split; 0 corrupt files |
| **Combined** | 919 | 975 | 1,894 | Audited `RGB` mode; stray `.DS_Store` files removed |

---

## CNN Architecture

Built to match the project scope specification (`2,150,946` total/trainable parameters at `128x128x3` input):

1. **Input Layer:** `(128, 128, 3)` normalized RGB tensor
2. **Convolutional Layer 1:** `Conv2D(32, kernel_size=(5, 5), padding="same", activation="relu")`
3. **Pooling Layer 1:** `MaxPooling2D(pool_size=(2, 2), strides=2)`
4. **Convolutional Layer 2:** `Conv2D(64, kernel_size=(5, 5), padding="same", activation="relu")`
5. **Pooling Layer 2:** `MaxPooling2D(pool_size=(2, 2), strides=2)`
6. **Flatten & Dense Layer:** `Flatten()` -> `Dense(fc_size=32, activation="relu")`
7. **Dropout Layer:** `Dropout(0.4)`
8. **Output Layer:** `Dense(2, activation="softmax")` compiled with `Adam(learning_rate=1e-3)` and `categorical_crossentropy`

---

## Benchmark Results (100, 200 & 300 Iterations)

| Iterations | Train Loss | Train Accuracy | Test Loss | Test Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **100** | 0.7318 | 0.4908 | 0.6930 | 0.5167 |
| **200** | 0.7035 | 0.5224 | 0.6804 | 0.5952 |
| **300** | 0.6916 | 0.5496 | 0.5996 | 0.6786 |

* **Key Takeaway:** Test loss decreases monotonically from `0.6930` to `0.5996` while test accuracy rises from `51.67%` to `67.86%` across the three iteration checkpoints with no severe overfitting observed at `300` iterations.

---

## Repository Architecture

```text
CEP1_Pet_Classification_Model/
│
├── data/
│   ├── processed/                          # Manifests, class mappings, & iteration run logs
│   └── raw/
│       ├── test/                           # Evaluation images (210 Cats, 210 Dogs)
│       │   ├── cats/
│       │   └── dogs/
│       └── train/                          # Training images (709 Cats, 765 Dogs)
│           ├── cats/
│           └── dogs/
│
├── model/                                  # Saved model checkpoints (.keras)
│
├── notebooks/
│   └── 01_pet_classification_cnn.ipynb     # Audit, preprocessing, CNN build, 100/200/300-iter runs & plots
│
├── outputs/
│   ├── figures/                            # 01_pet_cnn_100_200_300_iters_benchmark.png
│   ├── reports/                            # Project summaries & evaluation write-ups
│   └── tables/                             # pet_cnn_100_200_300_iters_report.csv
│
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py                    # Image loading, resizing, normalization, & batching helpers
│   ├── model.py                            # Scoped CNN builder
│   └── evaluate.py                         # Iteration runner & metric reporting helpers
│
├── .gitignore
├── README.md
└── requirements.txt