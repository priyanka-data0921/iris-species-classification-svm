# Iris Species Classification Using Support Vector Machine (SVM)

## Project Overview

This project explores how machine learning can classify Iris flowers into two species — Setosa and Versicolor — using four measurable attributes: sepal length, sepal width, petal length, and petal width.

The goal is not only to build a classification model, but also to understand the decisions involved in taking a machine learning idea from problem framing through model evaluation.

## The Problem

A classification system can identify a flower species from its physical measurements. In a business setting, similar approaches can support use cases such as customer categorization, support-case routing, or transaction review.

This project uses the Iris dataset as a simple, controlled example of a broader classification problem.

## Why Support Vector Machine (SVM)?

A Support Vector Machine was selected because it finds a decision boundary that separates classes. A linear kernel provides a straightforward baseline for this two-class dataset.

SVM is sensitive to feature scales, so the workflow standardizes the input features before model training. A scikit-learn pipeline keeps preprocessing and classification together so the same transformation is applied during training and prediction.

## Approach

1. **Understand the data** — inspect dataset dimensions, feature columns, class distribution, and average measurements by class.
2. **Frame the prediction task** — use the four flower measurements as input features and species as the target label.
3. **Create train and test sets** — reserve 20% of observations for evaluation and use stratification to preserve class proportions.
4. **Build the model pipeline** — standardize the features and train an SVM classifier using a linear kernel with C=1.0.
5. **Evaluate predictions** — review accuracy, the confusion matrix, and the classification report.

## Results

On the selected 20-record test set, the model correctly classified all 20 observations:

- **Test accuracy:** 100%
- **Setosa:** 10 of 10 correctly classified
- **Versicolor:** 10 of 10 correctly classified
- **Confusion matrix:** no false positives or false negatives in this test split

This is an encouraging result for this dataset and split, but it is not proof of production-level performance. A larger independent test set, cross-validation, and testing on data collected under real operating conditions would be needed before deployment.

## AI Product Management Perspective

This project is also an exercise in thinking like an AI Product Manager. It highlights important decisions beyond writing model code.

### 1. Start with the problem, not the algorithm
The first product question is what decision the model is expected to support. Here, the task is to identify a species from measurements. In a business product, a similar question might be which customer segment a record belongs to or how an incoming case should be routed.

### 2. Understand the data before building
Checking class balance, feature values, and data quality helps establish whether the data is suitable for the intended prediction. A product manager should ask where the data came from, whether it represents real operating conditions, and whether important groups or cases are missing.

### 3. Make an informed algorithm choice
Choosing a linear SVM is a deliberate starting point for this two-class example. An AI Product Manager should understand why an approach was selected, its trade-offs, and what alternatives might be evaluated. Model selection should reflect the problem, data, interpretability needs, performance, and operational constraints—not simply algorithm complexity.

### 4. Evaluate with the right measures
Accuracy alone does not explain which errors a model makes. The confusion matrix and precision, recall, and F1-score provide a more useful view of classification outcomes. In a real product, the cost of false positives and false negatives should influence which metrics matter most.

### 5. Connect model performance to user and business value
A model is useful only when its predictions improve a real workflow or decision. Before integrating it into a product, the team should define who uses the prediction, what action follows, how errors are handled, and how success will be measured.

### 6. Plan for responsible deployment
A 100% result on a small test split is not sufficient evidence for launch. Production readiness would require representative data, broader validation, monitoring for changes in data, clear handling of uncertain predictions, and a human review path where mistakes could have meaningful consequences.

## Key Learning

Building an AI feature is not just about training a model. It involves understanding the problem, validating the data, selecting an appropriate approach, evaluating the types of errors, and deciding whether the solution is useful and safe in its intended workflow. That end-to-end perspective is central to AI Product Management.

## Repository Contents

- `iris_species_classification.ipynb` — notebook with data exploration, the SVM pipeline, predictions, and evaluation.
- `Model_5_data.csv` — dataset used by the notebook.
- `requirements.txt` — Python package dependencies.

## Run the Project

1. Clone or download this repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `iris_species_classification.ipynb` in Jupyter Notebook or JupyterLab.
4. Run the notebook cells in order.

## Tools and Technologies

Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn, Jupyter Notebook.

## Limitations

- The dataset contains 100 observations and only two species.
- The reported result is based on one 80/20 train-test split.
- The model has not been validated on newly collected or production data.
- The project demonstrates a classification workflow; it is not a deployed application.
