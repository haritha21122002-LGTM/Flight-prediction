# Airwise Flight Price Predictor

A Flask application that estimates flight prices using a Scikit-learn machine learning pipeline. The training script compares Linear Regression, Decision Tree, and Random Forest models, then saves the model with the highest R² score.

## Project Overview

Airwise Flight Price Predictor is a machine learning project designed to predict flight ticket prices based on various flight-related features. It combines Python, Scikit-learn, and Flask to provide an interactive web-based prediction system.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Flask
- HTML & CSS
- SQLite

## Run Locally

1. Install Python and the packages listed in `requirements.txt`.
2. In this folder, install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Train the model from the included dataset:

   ```powershell
   python pre.py
   ```

4. Start the web app:

   ```powershell
   python app.py
   ```

5. Open the application in your browser:

   http://127.0.0.1:5000

## Model Training

The training script compares three machine learning algorithms:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

The model with the highest R² score is selected and saved for future predictions.

## Author

**HARITHA K**  
Aspiring Data Analyst & Data Scientist

Passionate about Data Analytics, Machine Learning, Python, SQL, and Data Visualization.

