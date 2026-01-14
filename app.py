import numpy as np
from flask import Flask,request,render_template
import pickle

#create the flask app we use to run our model
flask_app = Flask(__name__)
model = pickle.load(open("model.pkl","rb"))

#we create a default route for the Home
@flask_app.route("/")
def Home():
    return render_template("index.html")
# a prediction router
@flask_app.route("/predict", methods=["POST"])
def predict():
    float_feature=[float(x) for x in request.form.values()]
    #features = [np.array(float_feature)]
    prediction = model.predict([float_feature])
    return render_template("index.html",prediction_text="The Predicted crop is {}".format(prediction))
# we write a main function to run this route
if __name__ == "__main__":
    flask_app.run(host="0.0.0.0", port=5000)