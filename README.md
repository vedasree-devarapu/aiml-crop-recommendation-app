#  Crop Recommendation & Soil Analyzer App

##  Project Overview

The **Crop Recommendation & Soil Analyzer App** is an AI and Machine Learning-based application developed to help farmers identify suitable crops based on soil nutrients and environmental conditions.

The application uses a **Random Forest Classifier** trained on the Crop Recommendation Dataset. Users can enter soil and climate details, and the model predicts the most suitable crop for the given conditions.

The project aims to demonstrate how Artificial Intelligence and Machine Learning can be applied in agriculture to support better crop selection and decision-making.

##  Project Objectives

- To analyze soil nutrient values such as Nitrogen (N), Phosphorus (P), and Potassium (K).
- To consider environmental conditions such as temperature, humidity, pH, and rainfall.
- To develop a machine learning model using the Random Forest algorithm.
- To recommend suitable crops based on user input.
- To build an interactive and user-friendly web application.
- To understand the practical application of AI and Machine Learning in agriculture.

##  Input Parameters

The application accepts the following seven input parameters:

| Parameter | Description |
|---|---|
| Nitrogen (N) | Nitrogen content in the soil |
| Phosphorus (P) | Phosphorus content in the soil |
| Potassium (K) | Potassium content in the soil |
| Temperature | Environmental temperature |
| Humidity | Moisture present in the air |
| pH | Soil acidity or alkalinity level |
| Rainfall | Amount of rainfall |

##  Machine Learning Algorithm

**Algorithm Used:** Random Forest Classifier

Random Forest is a supervised machine learning algorithm that combines multiple decision trees to make a prediction.

### Model Configuration

- Algorithm: Random Forest Classifier
- Number of Trees: 100
- Random State: 42
- Training Data: 80%
- Testing Data: 20%
- Target Variable: Crop Label

The model is trained using the Crop Recommendation Dataset and saved as a `.pkl` file using Joblib.

##  Dataset

The project uses the **Crop Recommendation Dataset** available on Kaggle.

**Dataset Link:**  
https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

The dataset contains soil and environmental information along with the corresponding crop labels. It is used to train and evaluate the machine learning model.

##  Application Features

### 1. Home
- Introduces the Crop Recommendation project.
- Explains the purpose of the application.
- Displays the important input parameters used for crop prediction.

### 2. Recommend Crop
- Allows users to enter soil and environmental values.
- Uses the trained Random Forest model to predict a suitable crop.
- Displays the recommended crop.
- Shows the top three crop recommendations with their model scores.

### 3. Model Analysis
- Displays a confusion matrix to examine model predictions.
- Shows feature importance to understand which input features influence the model.
- Displays crop distribution in the dataset using a graph.

### 4. Technology Used
Displays the technologies and tools used to develop the project, including Python, Pandas, NumPy, Scikit-learn, Random Forest, Streamlit, Google Colab, and Joblib.

### 5. About
- Provides information about the project.
- Explains the project's purpose and objectives.
- Describes possible future improvements.
