# 🌸 Project 2: Data Classification Using AI

## Overview

This project is part of the DecodeLabs AI Internship.

The objective is to build a basic Machine Learning classification model using the Iris dataset. The model is trained using the K-Nearest Neighbors (KNN) algorithm to classify Iris flowers into one of three species based on their measurements.

---

## Project Goal

- Load and understand the Iris dataset.
- Preprocess the data using feature scaling.
- Split the dataset into training and testing sets.
- Train a K-Nearest Neighbors (KNN) classification model.
- Evaluate the model using Accuracy, F1 Score, and Confusion Matrix.
- Predict the class of a new flower based on user input.

---

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib

---

## Dataset

The project uses the **Iris Dataset**, which contains:

- 150 flower samples
- 4 input features
  - Sepal Length
  - Sepal Width
  - Petal Length
  - Petal Width
- 3 flower classes
  - Setosa
  - Versicolor
  - Virginica

---

## Machine Learning Workflow

1. Load the Iris dataset.
2. Convert the dataset into a Pandas DataFrame.
3. Split the data into training and testing sets.
4. Apply StandardScaler for feature scaling.
5. Train the KNN classifier.
6. Predict flower classes.
7. Evaluate the model using:
   - Accuracy
   - F1 Score
   - Confusion Matrix
8. Accept user input and predict the flower species.

---

## Results

The model achieved:

- Accuracy: **100%**
- F1 Score: **1.00**

The project also displays a Confusion Matrix for visual evaluation.

---

## How to Run

Install the required libraries:

```bash
pip install pandas scikit-learn matplotlib
```

Run the program:

```bash
python iris_classification.py
```

Enter the flower measurements when prompted to receive a prediction.

---

## Project Structure

```
Project2_Data_Classification/
│
├── iris_classification.py
├── README.md
├── requirements.txt
└── screenshots/
    ├── terminal_output_1.png
    ├── terminal_output_2.png
    └── confusion_matrix.png
```

---

## Screenshots

### Model Output

![Model Output](screenshots/terminal_output_1.png)

### Model Evaluation Results

![Evaluation Results](screenshots/terminal_output_2.png)

### Confusion Matrix

![Confusion Matrix](screenshots/confusion_matrix.png)

---

## Skills Demonstrated

- Data Handling
- Data Preprocessing
- Feature Scaling
- Supervised Machine Learning
- K-Nearest Neighbors (KNN)
- Model Training
- Model Evaluation
- Data Classification

---

## Author

**Mahnoor Ansari**

Developed as part of the **DecodeLabs AI Internship – Project 2**