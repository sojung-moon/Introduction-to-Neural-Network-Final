# Neural Networks Final Project - MATLAB Code
So Jung Moon / #2023199117

This is the Bayesian regularization MLP project (small-sample medical
diagnosis). It compares no regularization vs. fixed weight decay vs.
Bayesian regularization on the Pima Diabetes and Heart Disease
datasets, for different training set sizes (n = 50, 100, 200, full).

## What it produces

A `results` folder containing:
- `results_table.csv` - every accuracy / AUC / variance / gamma
  number for all 24 combinations (2 datasets x 4 sample sizes x 3
  methods)
- `fig_accuracy_vs_n.png` - accuracy vs. training set size, all 3
  methods, both datasets
- `fig_effective_params_vs_n.png` - effective number of parameters
  (gamma) vs. training set size, Bayesian method only

## Data setup

Put the 2 datasets in `data/` folder next to `project.m`:

**data/pima-indians-diabetes.csv**
https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv

**data/heart_disease_cleveland.csv**
https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data

## Notes

- Exact results can still shift slightly between MATLAB versions
  because of small differences in how rand() is implemented.
- The Jacobian is built with a for-loop over every training sample,
  since that's the most direct way to follow the textbook.
- A couple of small safety checks were added inside
  trainOneNetwork() for the Bayesian regularization part. Without
  these, the algorithm can become numerically unstable on very
  small training sets.