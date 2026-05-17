# Iris Species Prediction using ANN

A simple deep learning project that classifies Iris flower species using an Artificial Neural Network.

The model takes four flower measurements as input:

- Sepal length
- Sepal width
- Petal length
- Petal width

and predicts one of the three Iris species:

- Setosa
- Versicolor
- Virginica

## Project Overview

This project includes:

- Data preprocessing
- Feature scaling using StandardScaler
- ANN model training using TensorFlow/Keras
- Model saving and loading
- A Streamlit web app for predictions

## Tech Stack

- Python
- TensorFlow / Keras
- Pandas
- NumPy
- Scikit-learn
- Streamlit

## Files

```text
app.py                 Streamlit web application
iris_model.keras       Saved trained ANN model
iris_scaler.pkl        Saved scaler used during preprocessing
iris_columns.pkl       Saved feature column order
iris_ann_model.ipynb   Training notebook
requirements.txt       Required Python packages
