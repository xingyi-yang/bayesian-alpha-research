# Bayesian Alpha Research

## Overview

This project develops and evaluates equity alpha factors using a systematic quantitative research workflow. The goal is to identify predictive signals for future stock returns, combine them into composite alpha scores, and evaluate their effectiveness using industry-standard factor research techniques.

The research evolves from traditional factor construction and weighting schemes to machine learning models and serves as a foundation for future Bayesian alpha research.

---

# Data

## Universe

* S&P 500 constituents
* Daily price and volume data from Yahoo Finance
* Sample period: 2018 – Present

## Universe Filtering

* Top 300 stocks by dollar volume
* Minimum 252 trading days of history

---

# Prediction Targets

Forward returns are computed as prediction labels.

| Label         | Horizon       |
| ------------- | ------------- |
| `fwd_ret_1d`  | 1 trading day |
| `fwd_ret_5d`  | 1 week        |
| `fwd_ret_10d` | 2 weeks       |
| `fwd_ret_21d` | 1 month       |
| `fwd_ret_63d` | 1 quarter     |

---

# Factor Engineering

## Core Factors

### Momentum

Measures intermediate-term trend persistence.

Feature:

```python
momentum_252_21
```

Construction:

* 252-day lookback
* 21-day skip period

---

### Short-Term Reversal

Measures mean reversion.

Feature:

```python
reversal_21
```

Construction:

* Previous 21-day return

---

### Volatility

Measures realized price variability.

Feature:

```python
vol
```

Construction:

* Rolling 21-day standard deviation of daily returns

---

### Liquidity

Measures trading activity.

Feature:

```python
log_dollar_volume_21
```

Construction:

* Rolling 21-day average dollar volume
* Log transformed

---

### RSI

Measures momentum exhaustion.

Feature:

```python
rsi_14
```

Construction:

* 14-day Relative Strength Index

---

## Expanded Factors

### Medium-Term Momentum

Features:

```python
momentum_126_21
momentum_63_21
```

---

### Long-Term Volatility

Feature:

```python
vol_63
```

Construction:

* Rolling 63-day volatility

---

### Volatility Regime

Feature:

```python
vol_ratio_21_63
```

Construction:

* Ratio of short-term to long-term volatility

---

### Trend Strength

Features:

```python
distance_to_200dma
distance_to_52w_high
```

Construction:

* Distance from 200-day moving average
* Distance from 52-week high

---

### Volume Surprise

Feature:

```python
volume_surprise_21_63
```

Construction:

* Relative increase in recent trading activity

---

# Cross-Sectional Normalization

All factors are standardized cross-sectionally each day:

```python
factor_zscore
```

Examples:

```python
momentum_252_21_zscore
vol_zscore
reversal_21_zscore
rsi_14_zscore
log_dollar_volume_21_zscore
```

---

# Information Coefficient (IC) Analysis

## Methodology

For each trading date:

1. Rank stocks by factor value
2. Rank stocks by future return
3. Compute Spearman rank correlation

This produces a daily Information Coefficient (IC).

---

## Evaluation Metrics

For each factor and horizon:

* Mean IC
* IC Standard Deviation
* ICIR (Information Coefficient Information Ratio)
* IC t-statistic

---

# Rolling IC Analysis

Rolling statistics are computed using a 126-day rolling window.

Metrics:

* Rolling Mean IC
* Rolling IC Standard Deviation
* Rolling ICIR

Purpose:

* Evaluate factor stability
* Detect regime changes
* Support adaptive weighting schemes

---

# Factor Direction Alignment

Factors with negative predictive relationships are flipped.

```python
reversal_21_zscore_flipped
rsi_14_zscore_flipped
log_dollar_volume_21_zscore_flipped
distance_to_52w_high_zscore_flipped
```

After flipping:

> Higher factor values correspond to higher expected future returns.

---

# Alpha Construction

## 1. Equal-Weight Alpha

Feature:

```python
alpha_score_zscore
```

Components:

* Momentum
* Volatility
* Reversal
* RSI
* Liquidity

Weights:

```text
20% each
```

---

## 2. Static IC-Weighted Alpha

Feature:

```python
alpha_score_ic_weighted
```

Factor weights are proportional to historical mean IC.

---

## 3. Dynamic IC-Weighted Alpha

Feature:

```python
alpha_score_dynamic_ic
```

Weights are estimated using:

```python
rolling_ic_mean_lag1
```

from a 126-day rolling IC window.

Purpose:

* Adapt to changing market regimes
* Emphasize recently effective factors

---

# Feature Selection Results

Information Coefficient analysis identified the strongest factors.

## Strongest Factors

| Factor                              | 21D Mean IC |
| ----------------------------------- | ----------: |
| vol_63_zscore                       |       0.034 |
| vol_zscore                          |       0.032 |
| distance_to_52w_high_zscore_flipped |       0.016 |
| reversal_21_zscore_flipped          |       0.013 |
| log_dollar_volume_21_zscore_flipped |       0.011 |

## Final Modeling Feature Set

```python
momentum_252_21_zscore
vol_zscore
reversal_21_zscore_flipped
rsi_14_zscore_flipped
log_dollar_volume_21_zscore_flipped
momentum_126_21_zscore
vol_63_zscore
distance_to_52w_high_zscore_flipped
```

---

# Machine Learning Models

## Train/Test Split

Training Period:

```text
2018-01-01 to 2022-12-31
```

Testing Period:

```text
2023-01-01 onward
```

Target:

```python
fwd_ret_21d
```

---

## Ridge Regression

Mean IC:

```text
0.0323
```

ICIR:

```text
0.1717
```

---

## Lasso Regression

Mean IC:

```text
0.0370
```

ICIR:

```text
0.1807
```

Selected Factors:

* vol_zscore
* reversal_21_zscore_flipped
* log_dollar_volume_21_zscore_flipped
* vol_63_zscore
* distance_to_52w_high_zscore_flipped

Lasso emerged as the strongest linear machine learning model.

---

## Elastic Net

Mean IC:

```text
0.0360
```

ICIR:

```text
0.1774
```

Performance was similar to Lasso and substantially better than Ridge.

---

## XGBoost

A cross-validated XGBoost model was evaluated using TimeSeriesSplit cross-validation.

Best Hyperparameters:

```text
subsample = 0.7
reg_lambda = 1.0
reg_alpha = 1.0
n_estimators = 200
max_depth = 2
learning_rate = 0.01
colsample_bytree = 0.8
```

Top Feature Importances:

1. vol_63_zscore
2. log_dollar_volume_21_zscore_flipped
3. vol_zscore
4. distance_to_52w_high_zscore_flipped

Mean IC:

```text
0.0095
```

Result:

XGBoost significantly underperformed both linear models and factor-weighted alpha models, suggesting that the predictive structure of the current factor set is largely linear.

---

# Model Ranking (Mean IC)

| Model              | Mean IC |
| ------------------ | ------: |
| Dynamic IC Alpha   |  0.0430 |
| Lasso Alpha        |  0.0370 |
| Elastic Net Alpha  |  0.0360 |
| Ridge Alpha        |  0.0323 |
| Static IC Alpha    |  0.0261 |
| XGBoost Alpha      |  0.0095 |
| Equal Weight Alpha |  0.0090 |

---

# Quantile Analysis

## Methodology

For each rebalance date:

1. Rank stocks into 5 quantiles
2. Compute average future return per quantile
3. Compare top and bottom quantiles

Rebalancing:

```text
Every 21 trading days
```

Target:

```python
fwd_ret_21d
```

---

# Quantile Portfolio Results

## Long-Short Spread (Q5 − Q1)

| Model              | Long-Short Spread |
| ------------------ | ----------------: |
| Lasso Alpha        |             2.42% |
| Elastic Net Alpha  |             2.37% |
| Ridge Alpha        |             2.20% |
| Static IC Alpha    |             2.17% |
| Dynamic IC Alpha   |             1.53% |
| Equal Weight Alpha |             1.43% |

---

## Key Observation

The highest Information Coefficient model was not the highest portfolio-return model.

* Dynamic IC Alpha achieved the highest forecasting accuracy.
* Lasso Alpha achieved the highest portfolio spread.

This highlights the distinction between:

* Prediction quality (IC)
* Investability (portfolio performance)

---

# Key Findings

## Strongest Standalone Factor

### Volatility

Both short-term and long-term volatility emerged as the strongest predictors.

| Factor        | Mean IC (21D) |
| ------------- | ------------: |
| vol_63_zscore |         0.034 |
| vol_zscore    |         0.032 |

Volatility consistently demonstrated the strongest predictive power among all standalone factors.

---

## Dynamic IC Weighting

Dynamic weighting achieved the highest predictive performance.

| Model              | Mean IC |
| ------------------ | ------: |
| Dynamic IC Alpha   |  0.0430 |
| Static IC Alpha    |  0.0261 |
| Equal Weight Alpha |  0.0090 |

Dynamic weighting substantially improved cross-sectional ranking quality.

---

## Machine Learning

Machine learning models significantly improved upon static weighting approaches.

| Model       | Mean IC |
| ----------- | ------: |
| Lasso       |  0.0370 |
| Elastic Net |  0.0360 |
| Ridge       |  0.0323 |

Feature selection proved more valuable than increased model complexity.

---

## XGBoost

Despite nonlinear modeling capability, XGBoost failed to outperform linear models.

This suggests:

* Current factors contain mostly linear predictive structure
* Feature engineering is more valuable than model complexity
* Additional nonlinear models may require a richer factor library

---

# Current Best Models

## Best Forecasting Model

```python
alpha_score_dynamic_ic
```

Characteristics:

* Highest Mean IC
* Highest ICIR
* Strongest forecasting signal

---

## Best Investable Model

```python
lasso_alpha
```

Characteristics:

* Largest long-short spread
* Strong quantile monotonicity
* Sparse and interpretable factor selection

---

# Future Work

## Bayesian Models

Planned extensions:

* Bayesian Ridge Regression
* Bayesian Linear Regression
* Bayesian Dynamic Factor Weighting
* Bayesian Model Averaging

## Alpha Ensembles

Potential combinations:

```python
ensemble_alpha =
0.5 * alpha_score_dynamic_ic +
0.5 * lasso_alpha
```

## Portfolio Construction

Future enhancements:

* Transaction costs
* Turnover analysis
* Sector-neutral portfolios
* Beta-neutral portfolios
* Risk-adjusted optimization

## Factor Expansion

Potential future factors:

* Earnings momentum
* Quality factors
* Analyst revisions
* Idiosyncratic volatility
* Sector-relative signals

---

# Project Structure

```text
src/
├── data/
├── features/
│   ├── feature_pipeline.py
│   ├── alpha.py
│   ├── dynamic_alpha.py
│   └── expanded_features.py
│
├── evaluation/
│   ├── ic_analysis.py
│   ├── quantile_analysis.py
│   └── plotting.py
│
├── models/
│   ├── linear_models.py
│   └── tree_models.py
│
scripts/
├── 01_download_data.py
├── 02_create_labels.py
├── 03_build_features.py
├── 04_ic_anal
```
