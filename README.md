# Day 5 - AI/ML Internship
## Student Performance Prediction - Model Comparison

## Overview

This project is part of Day 5 of the AI/ML Internship at HisabDo.

The goal of this task is to train and compare two different machine learning classification models for predicting student performance.

The two models used in this project are:

- Logistic Regression
- Decision Tree

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

## Problem Statement

The purpose of this project is to predict student performance based on their academic information.

The model uses the student's:

- Attendance
- Assignment Score
- Midterm Score

to predict the student's performance category.

The target variable contains two classes:

- `1` = Positive performance
- `0` = Lower performance

---

## Dataset

The dataset contains information about 40 students.

The dataset includes:

- Student Name
- Age
- Gender
- Course
- Attendance
- Assignment Score
- Midterm Score
- Final Score
- Target

For this machine learning task, the following features were selected:

- Attendance
- Assignment Score
- Midterm Score

The target variable is:

- Target

The dataset is stored in:

`student_performance.csv`

---

## Data Preparation

The dataset was first loaded using Pandas.

Missing values were checked using:

```python
df.isnull().sum()
