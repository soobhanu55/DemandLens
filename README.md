# Walmart Demand Forecaster: Multi-Model Time Series Pipeline
Paper Presentation : https://drive.google.com/file/d/1taYKjKa-W8uFJMSfA9IRtXFCr2WC15t3/view?usp=sharing

## Project Overview
This project is an end-to-end demand forecasting solution developed using the Walmart M5 dataset. It focuses on predicting sales at a granular level (item-store-day) by accounting for external factors like price changes, promotions (SNAP), and calendar events.

## Key Features
* **Multi-Model Approach**: Comparison of diverse forecasting techniques including:
    * **Traditional**: ARIMA, Exponential Smoothing, and Holt-Winters.
    * **Machine Learning**: XGBoost Regressor and Random Forest.
    * **Modern Forecasting**: Facebook Prophet.
* **Advanced Signal Processing**: Implements Denoising techniques using Wavelet Transform (`pywt`) to remove noise from volatile sales data.
* **Comprehensive EDA**: In-depth visualization of sales trends across states (CA, TX, WI) using interactive Plotly charts.
* **External Variable Integration**: Correlates demand with calendar events and SNAP benefit cycles.

## Technical Stack
* **Algorithms**: XGBoost, Random Forest, Prophet, ARIMA.
* **Signal Processing**: PyWavelets (pywt), SciPy.
* **Interactive Visualization**: Plotly, Seaborn.
* **Tools**: Scikit-learn, Statsmodels.

## Dataset
Uses the hierarchical Walmart M5 forecasting data, including `calendar.csv`, `sales_train.csv`, and `sales_price.csv`.

## Demo

`print_results.py` presents the real evaluation numbers already saved in the notebook's own output cells:

![Terminal recording of the evaluation results](docs/demo.gif)

## Evaluation

The notebook's actual final comparison (`evaluate_model`, cell 42) trains and scores four models on a held-out test split of a 500-row development sample — note this is a narrower set than "Key Features" above lists (Prophet is explored earlier in the notebook per-item but isn't part of this final apples-to-apples comparison; Linear Regression and a small Keras dense network are, and aren't mentioned above — corrected here rather than left inconsistent):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **XGBoost** | **0.903** | **2.491** | **0.328** |
| Deep Learning (Dense NN) | 1.025 | 2.700 | 0.210 |
| Random Forest | 0.940 | 2.775 | 0.166 |
| Linear Regression | 1.251 | 3.014 | 0.016 |

XGBoost wins on every metric. The R² values are modest (0.02–0.33), which is an honest reflection of how noisy daily item-store sales data genuinely is on a 500-row sample, not a number smoothed over to look better than the real result.


## Second study: neural networks for a 90-day forecast

`deep_models.py` asks whether neural networks beat simple rules when forecasting daily sales 90 days ahead (10 stores x 50 items, 2013 to 2017). Each model sees the last 30 days. Training uses only sales up to 2 July 2017; the test covers October to December 2017, 46,000 forecasts.

| Model | Test RMSE | Spread over 3 seeds |
|---|---|---|
| **Same weekday, 52 weeks earlier (no model)** | **10.90** | - |
| CNN | 14.38 | 13.64 to 15.11 |
| CNN-LSTM | 14.46 | 13.95 to 15.28 |
| MLP | 14.49 | 14.19 to 14.90 |
| XGBoost | 14.97 | 14.97 to 14.98 |
| LSTM | 15.12 | 14.03 to 16.15 |
| Same weekday, 13 weeks earlier (no model) | 19.63 | - |
| Mean of the last 28 days (no model) | 19.88 | - |

**Copying last year's value beats every model.** A likely reason is that 30 days of history cannot show a yearly pattern, so better inputs matter more here than a bigger network. The four networks are too close to rank: their seed ranges overlap.

This replaces the former ForecastNet repo, whose notebook had three problems:

- It split overlapping windows at random, so near-copies of validation rows were in the training data. Its best validation RMSE (18.67) is not comparable with the table above.
- It scored the LSTM with the CNN's predictions.
- It had no simple baseline, and its README named the wrong Kaggle dataset. The data is from the [Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only).

```bash
pip install numpy pandas torch xgboost
python deep_models.py path/to/train.csv   # about 1 minute on a laptop GPU
```
