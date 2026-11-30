
from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import joblib
from pathlib import Path
import sqlite3
from datetime import datetime

app = Flask(__name__)

# Load the trained model from this project's folder, regardless of the
# directory used to start Flask.
MODEL_PATH = Path(__file__).resolve().parent / "flight_price_prediction_model.pkl"
HISTORY_DB = Path(__file__).resolve().parent / "prediction_history.db"
if not MODEL_PATH.is_file() or MODEL_PATH.stat().st_size == 0:
    raise RuntimeError(
        f"The trained model is missing or empty: {MODEL_PATH}. "
        "From the project folder, run `py pre.py` to train and save it, "
        "then restart the app."
    )

model = joblib.load(MODEL_PATH)


def get_history_connection():
    connection = sqlite3.connect(HISTORY_DB)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_history():
    with get_history_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                airline TEXT NOT NULL,
                destination TEXT NOT NULL,
                predicted_price REAL NOT NULL,
                predicted_at TEXT NOT NULL
            )
        """)


initialize_history()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/insights")
def insights():
    """Show summary charts based on the flight dataset."""
    data_path = Path(__file__).resolve().parent / "Clean_Dataset.csv"
    if not data_path.is_file():
        return render_template("insights.html", error="Clean_Dataset.csv was not found beside app.py."), 404

    df = pd.read_csv(
        data_path,
        usecols=["airline", "class", "destination_city", "stops", "days_left", "price"],
    )
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["days_left"] = pd.to_numeric(df["days_left"], errors="coerce")
    df = df.dropna(subset=["airline", "class", "destination_city", "stops", "days_left", "price"])

    airline_fares = df.groupby("airline")["price"].mean().sort_values()
    class_fares = df.groupby("class")["price"].mean()
    booking_fares = df.groupby("days_left")["price"].mean().sort_index()
    destination_fares = df.groupby("destination_city")["price"].mean().sort_values()
    stop_fares = df.groupby("stops")["price"].mean().reindex(["zero", "one", "two_or_more"]).dropna()

    return render_template(
        "insights.html",
        airline_labels=airline_fares.index.tolist(),
        airline_values=airline_fares.round(0).astype(int).tolist(),
        class_labels=class_fares.index.tolist(),
        class_values=class_fares.round(0).astype(int).tolist(),
        days_labels=booking_fares.index.astype(int).tolist(),
        days_values=booking_fares.round(0).astype(int).tolist(),
        destination_labels=destination_fares.index.tolist(),
        destination_values=destination_fares.round(0).astype(int).tolist(),
        stops_labels=stop_fares.index.tolist(),
        stops_values=stop_fares.round(0).astype(int).tolist(),
        records_analyzed=len(df),
        average_fare=round(float(df["price"].mean())),
        airlines_count=int(df["airline"].nunique()),
    )


@app.route("/history")
def history():
    with get_history_connection() as connection:
        predictions = connection.execute(
            "SELECT airline, destination, predicted_price, predicted_at "
            "FROM prediction_history ORDER BY id DESC"
        ).fetchall()
    return render_template("history.html", predictions=predictions)


@app.route("/model-info")
def model_info():
    """Show basic details about the model loaded by this app."""
    estimator = model.named_steps.get("model") if hasattr(model, "named_steps") else model
    estimator_names = {
        "LinearRegression": "Linear Regression",
        "DecisionTreeRegressor": "Decision Tree",
        "RandomForestRegressor": "Random Forest",
    }
    active_model_name = estimator_names.get(type(estimator).__name__, type(estimator).__name__)
    return render_template(
        "model_info.html",
        model_name=active_model_name,
        model_file=MODEL_PATH.name,
    )


@app.route("/history/clear", methods=["POST"])
def clear_history():
    with get_history_connection() as connection:
        connection.execute("DELETE FROM prediction_history")
    return redirect(url_for("history"))


@app.route("/predict", methods=["POST"])
def predict():

    try:
        airline = request.form["airline"]
        source_city = request.form["source_city"]
        departure_time = request.form["departure_time"]
        stops = request.form["stops"]
        arrival_time = request.form["arrival_time"]
        destination_city = request.form["destination_city"]
        flight_class = request.form["class"]
        duration = float(request.form["duration"])
        days_left = int(request.form["days_left"])

        # Create input DataFrame
        input_data = pd.DataFrame([{
            "airline": airline,
            "source_city": source_city,
            "departure_time": departure_time,
            "stops": stops,
            "arrival_time": arrival_time,
            "destination_city": destination_city,
            "class": flight_class,
            "duration": duration,
            "days_left": days_left
        }])

        # Predict flight price
        prediction = model.predict(input_data)

        predicted_price = round(prediction[0], 2)

        with get_history_connection() as connection:
            connection.execute(
                "INSERT INTO prediction_history (airline, destination, predicted_price, predicted_at) "
                "VALUES (?, ?, ?, ?)",
                (airline, destination_city, predicted_price, datetime.now().strftime("%Y-%m-%d %H:%M")),
            )

        return render_template(
            "index.html",
            prediction=predicted_price,
            prediction_airline=airline,
            prediction_destination=destination_city,
        )

    except Exception as e:

        return render_template(
            "index.html",
            error=str(e)
        )


if __name__ == "__main__":
    # The Werkzeug reloader starts a second process in debug mode. Disabling it
    # keeps startup predictable on Windows while retaining the interactive
    # debugger for local development.
    app.run(debug=True, use_reloader=False)
