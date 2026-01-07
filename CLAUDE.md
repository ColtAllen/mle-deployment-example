# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

GCP data science pipeline deployment project for customer group profitability prediction. The goal is to predict which of two customer groups will be most profitable after a marketing campaign (multi-class classification: 0=neither profitable, 1=group 1, 2=group 2).

## Repository Structure

```
data/
  raw/           # Original dataset (customerGroups.csv)
  processed/     # Train/test splits (pre_campaign_features.csv, post_campaign_targets.csv)
  iterim/        # Intermediate transformations
notebooks/
  eda.ipynb          # Exploratory data analysis and feature engineering
  model_tuning.ipynb # CatBoost model training with Optuna hyperparameter optimization
```

## Data Pipeline

1. **Raw data**: `customerGroups.csv` contains paired customer group comparisons with 67 features
   - `g1_*` / `g2_*`: Features for groups 1 and 2 (1-20 are pre-campaign, 21 is post-campaign)
   - `c_*`: Comparison features between groups (1-27 pre-campaign, 28 post-campaign)
   - `target`: Classification label (0, 1, or 2)

2. **Feature types**:
   - Discrete/categorical: `c_5`, `c_6`, `c_7`, `c_8`, `c_24`
   - All other integer columns should be treated as continuous (high unique value counts)

3. **Train/test split**: Only use pre-campaign features (`g1_1`-`g1_20`, `g2_1`-`g2_20`, `c_1`-`c_27`) for prediction

## Modeling Stack

- **Framework**: CatBoost (`CatBoostClassifier`) with `MultiClass` loss function
- **Hyperparameter tuning**: Optuna with TPE sampler
- **Explainability**: SHAP for feature importance
- **Key libraries**: pandas, numpy, matplotlib, seaborn, scikit-learn, skimpy

## Running Notebooks

```bash
jupyter notebook notebooks/eda.ipynb
jupyter notebook notebooks/model_tuning.ipynb
```

## Evaluation Metrics

The project uses custom business-oriented metrics beyond accuracy:
- Profit lift calculation with configurable payoffs (correct target: +$100, wrong target: -$50, neither but targeted: -$100)
- Targeting accuracy for profitable campaigns only
- Value capture rate
