# Rainfall Prediction Models (2015–2024)

## Overview

This repository implements multiple machine learning and deep learning models for daily rainfall prediction using meteorological data.

The objective is to evaluate and compare different modeling approaches under a unified preprocessing and evaluation framework.

---

## Models Included

* SARIMAX (time series model)
* Random Forest (RF)
* Support Vector Machine (SVM)
* XGBoost
* LSTM
* CNN
* CNN-BiLSTM
* RNN-LSTM

---

## Dataset

* Daily data from **2015–2024**
* Target: `Rainfall(mm)`
* Features: meteorological variables

All models use:

* Time-based split (80% train / 20% test)
* Same preprocessing pipeline

---

## Usage

Run any model directly, for example:

```bash
python SARIMAX.py
python LSTM.py
python XGBoost.py
```

---

## Output

Each model generates a prediction file:

* `*_prediction.csv`

Including:

* Actual rainfall
* Predicted rainfall
* Absolute error

---

## Notes

* Negative predictions are clipped to zero
* No hyperparameter tuning is applied (baseline comparison)

---

## Author

Pengying Deng 

## Code Availability
The code used in this study is publicly available in this repository.
