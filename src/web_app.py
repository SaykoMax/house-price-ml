from flask import Flask, request, render_template
from src.model_inference import predict_price
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates")
)

@app.route("/", methods=["GET", "POST"])
def home():
    price = None

    if request.method == "POST":
        input_data = {
            "area": float(request.form["area"]),
            "bedrooms": int(request.form["bedrooms"]),
            "bathrooms": int(request.form["bathrooms"]),
            "age": int(request.form["age"]),
            "location": request.form["location"],
            "property_type": request.form["property_type"]
        }

        price = predict_price(input_data)

    return render_template("index.html", price=price)

if __name__ == "__main__":
    app.run(debug=True)
