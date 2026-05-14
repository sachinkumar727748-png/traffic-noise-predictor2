from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained models and scalers
model_A = joblib.load("model_A.pkl")
model_C = joblib.load("model_C.pkl")
scaler_A = joblib.load("scaler_A.pkl")
scaler_C = joblib.load("scaler_C.pkl")

@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        # Get input values from form
        two_w = float(request.form["two_w"])
        three_w = float(request.form["three_w"])
        car = float(request.form["car"])
        bus = float(request.form["bus"])
        tractor = float(request.form["tractor"])


        # Create dataframe (important for scaler compatibility)
        traffic = pd.DataFrame(
            [[two_w, three_w, car, bus, tractor]],
            columns=["2W", "3W", "Car/LMV", "Bus/Truck", "Tractor"]
        )

        # Scale input
        traffic_A_scaled = scaler_A.transform(traffic)
        traffic_C_scaled = scaler_C.transform(traffic)

        # Predict Leq
        leq_A = model_A.predict(traffic_A_scaled)[0]
        leq_C = model_C.predict(traffic_C_scaled)[0]

        # -----------------------------
        # Calculate PCU
        # -----------------------------
        pcu = (0.75 * two_w) + (1.2 * three_w) + car + (2.5 * bus) + (3 * tractor)

        # -----------------------------
        # Calculate PCNU (before multiply)
        # -----------------------------
        pcnu_A = 10 ** ((leq_A - 72) / 10)
        pcnu_C = 10 ** ((leq_C - 77) / 10)

        # -----------------------------
        # Multiply PCU × PCNU
        # -----------------------------
        pcnu_A_final = pcu * pcnu_A
        pcnu_C_final = pcu * pcnu_C

        return render_template(
            "index.html",
            leq_A=round(leq_A, 2),
            leq_C=round(leq_C, 2),
            pcu=round(pcu, 2),
            pcnu_A=round(pcnu_A_final, 2),
            pcnu_C=round(pcnu_C_final, 2)
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
