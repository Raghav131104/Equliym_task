# Handwritten Digit Recognition

A complete, reproducible solution for the `sklearn.datasets.load_digits` assessment. The source dataset has 1,797 labelled 8 x 8 grayscale images: every image is represented by 64 flattened numeric features, and each pixel is an intensity in the inclusive range **0 to 16**.

## What is included

- `train.py` loads the data, creates the required 80/20 stratified split (`random_state=42`), generates EDA figures, compares models in leakage-safe five-fold CV, evaluates only once on the held-out test set, and writes the fitted winner.
- `predict.py` loads the complete serialized pipeline and predicts from an 8 x 8 JSON matrix.
- `example_input.json` is a valid matrix drawn from the dataset format.
- `artifacts/` is created by training and contains `model.joblib`, `metrics.json`, and figures for examples, class frequencies, intensity distribution, confusion matrix, and errors.

## Requirements

- Python 3.10 or newer
- Packages in `requirements.txt`

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Reproduce the experiment

```bash
python train.py
```

This uses an 80% training / 20% held-out test partition, stratified by label with `random_state=42`. Model selection uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on training data only. Scaling is encapsulated in each relevant `Pipeline`, so validation folds and the test set never influence fitted preprocessing.

The candidates are:

| Model | Why it is included | Interpretability |
| --- | --- | --- |
| Most-frequent dummy | Minimum performance reference | Very high, but not useful for image structure |
| Standardized 3-NN | Local similarity baseline | Moderate: nearest examples are inspectable |
| Standardized multinomial logistic regression | Strong linear probabilistic classifier | High: per-class pixel weights can be inspected |

The script selects the highest mean CV accuracy, then fits that already-defined pipeline on all training rows and evaluates it exactly once on the held-out set. Exact CV means, runtimes, test metrics, classification report, and the labelled 10 x 10 confusion matrix are written to `artifacts/metrics.json` on each run.

### Verified run (scikit-learn 1.9.1)

| Model | Mean 5-fold CV accuracy | CV runtime |
| --- | ---: | ---: |
| KNN (k=3) | 0.9763 +/- 0.0075 | 0.191 s |
| Logistic Regression | 0.9680 +/- 0.0074 | 0.299 s |
| Dummy (most frequent) | 0.1009 +/- 0.0002 | 0.022 s |

KNN was selected because it had the highest mean training-CV accuracy. Its one-time held-out results on 360 test rows were: accuracy **0.9667**, macro precision **0.9678**, macro recall **0.9664**, and macro F1 **0.9663**. The exact JSON record is included so the figures and numerical claims can be audited or regenerated.

## Make a prediction

First run training, then run:

```bash
python predict.py example_input.json
```

To use another input:

```bash
python predict.py path/to/your_matrix.json --model artifacts/model.joblib
```

The JSON must be a list of exactly eight lists, each containing exactly eight finite numeric values from 0 through 16. The command prints the predicted digit and probabilities for all ten classes. Invalid shape, nonnumeric values, NaN/infinity, and values outside the valid range are rejected with a clear error and a nonzero exit status.

## Reading the figures and errors

`digit_examples.png`, `class_frequencies.png`, and `pixel_intensity_distribution.png` document the input data. `confusion_matrix.png` labels rows as actual classes and columns as predicted classes. `misclassified_examples.png` shows at least five wrong held-out predictions when that many exist, with actual and predicted labels.

In the verified run there were 12 incorrect predictions. The strongest recurring pattern was actual 8 predicted as 1 (3 cases), followed by actual 4 predicted as 7 (2 cases); 1/2, 3/2, 7/2, 8/2, and 9/4/6/8 each occurred once. At 8 x 8 resolution, faint or missing loops and endpoints can make an 8 resemble a 1 or a 7 resemble a 4. The error figure is the appropriate place to inspect these individual stroke-level ambiguities rather than infer them from aggregate metrics alone.

## Why a phone-camera image cannot be used directly

A phone photo has a different resolution, framing, background, lighting, perspective, stroke width, color representation, and intensity scale than this dataset. The model expects exactly 64 ordered values representing an aligned 8 x 8 grayscale image scaled to 0-16. A production system would need a preprocessing pipeline such as digit detection/cropping, perspective correction, grayscale conversion, background normalization, centering, resizing to 8 x 8, and intensity rescaling. Even then, the domain gap from the source dataset can reduce accuracy and should be validated with real camera images.


## AI Assistance Disclosure

- Assistance with debugging and resolving implementation issues.
- Improving code documentation and README organization.


