# XGBoost Classification – Bank Marketing Prediction

## 📌 Project Overview

This project focuses on building and evaluating an **XGBoost Classification Model** using Python and the Portuguese Bank Marketing dataset from the UCI Machine Learning Repository.

The objective is to predict whether a bank customer will subscribe to a term deposit based on customer information and telemarketing campaign-related features.

The project follows a structured machine learning workflow using Scikit-learn, XGBoost, and Scikit-Optimize, covering data exploration, preprocessing, model development, Bayesian hyperparameter optimisation, evaluation, and prediction.

## 🎯 Project Objectives

- Understand the fundamentals of XGBoost and Gradient Boosting.
- Explore and prepare the Bank Marketing dataset.
- Perform data cleaning, column selection, and feature renaming.
- Encode the target variable for binary classification.
- Separate input features and target variables.
- Perform stratified training and testing data splitting.
- Build a Scikit-learn pipeline combining TargetEncoder and XGBClassifier.
- Define an XGBoost hyperparameter search space.
- Implement Bayesian hyperparameter optimisation using BayesSearchCV.
- Apply cross-validation using ROC AUC scoring.
- Train and identify the best-performing XGBoost model.
- Evaluate model performance on training and testing data.
- Generate class predictions and probability estimates.
- Visualise and interpret feature importance.

## 🛠️ Technologies & Libraries

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Category Encoders
- Scikit-Optimize

## 📂 Dataset

**Dataset:** Portuguese Bank Marketing Dataset

**Source:** UCI Machine Learning Repository

The dataset contains information about customers and telemarketing campaigns conducted by a Portuguese bank.

**Prediction Target:**

Predict whether a customer subscribes to a term deposit.

| Target | Encoding |
| ------ | -------: |
| Yes    |        1 |
| No     |        0 |

**Machine Learning Problem:** Supervised Learning – Binary Classification.

## 📚 Project Implementation

The project follows these implementation stages:

### 01. Dataset Acquisition & Exploration

- Obtain the Portuguese Bank Marketing dataset.
- Load the dataset using Pandas.
- Inspect the first five observations.
- Examine dataset structure, column types, and missing values.
- Analyse the target variable distribution.

### 02. Data Cleaning & Preparation

- Identify and remove selected irrelevant columns.
- Rename columns for improved readability.
- Convert the target variable into numerical binary values.
- Prepare the dataset for machine learning.

### 03. Feature Engineering & Data Splitting

- Separate independent and dependent variables.
- Implement stratified train-test splitting.
- Allocate 80% of the data for training and 20% for testing.

### 04. XGBoost Classification Pipeline

- Import TargetEncoder and XGBClassifier.
- Configure the preprocessing and classification steps.
- Build a Scikit-learn Pipeline.
- Ensure preprocessing is performed consistently during model training and cross-validation.

### 05. Bayesian Hyperparameter Optimisation

- Understand XGBoost hyperparameters.
- Define the hyperparameter search space.
- Implement BayesSearchCV from Scikit-Optimize.
- Configure three-fold cross-validation.
- Evaluate ten sampled hyperparameter combinations.
- Use ROC AUC as the optimisation scoring metric.

### 06. Model Training & Best Parameter Selection

- Fit the Bayesian optimisation object using training data.
- Identify the best estimator.
- Examine the selected hyperparameter values.
- Retrieve the best cross-validation ROC AUC score.

### 07. Model Evaluation

- Evaluate the trained model using the held-out test dataset.
- Compare cross-validation and test ROC AUC scores.
- Examine the consistency of model performance.

### 08. Predictions & Feature Importance

- Generate predicted class labels using `predict()`.
- Generate predicted probabilities using `predict_proba()`.
- Extract the fitted XGBoost classifier.
- Visualise feature importance using `plot_importance()`.

## 📊 Evaluation Metric

**ROC AUC (Receiver Operating Characteristic – Area Under the Curve)**

ROC AUC is used to evaluate how effectively the classification model distinguishes between positive and negative classes.

A score closer to 1 indicates stronger classification discrimination.

## 📖 Key Learning Outcomes

By completing this project, I aim to strengthen my understanding of:

- Gradient Boosting and Extreme Gradient Boosting.
- Binary classification using XGBoost.
- Categorical feature encoding.
- Scikit-learn preprocessing pipelines.
- Data leakage prevention during cross-validation.
- Hyperparameter optimisation using Bayesian search.
- Cross-validation and ROC AUC evaluation.
- Model prediction and probability estimation.
- Feature importance and model interpretation.

## 📌 Project Status

**Status:** In Progress 🚧

This repository documents the practical implementation of an XGBoost classification workflow, including model development, experimentation, and evaluation.
