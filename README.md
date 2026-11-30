# Airwise Flight Price Predictor

Flask app that estimates flight prices with a scikit-learn pipeline. The training script compares Linear Regression, Decision Tree, and Random Forest, then saves the model with the highest R² score.

## Run locally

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

5. Open <http://127.0.0.1:5000> in a browser.

The generated model file and local prediction history database are ignored by Git. The model is created by `pre.py` when you set up the project.
