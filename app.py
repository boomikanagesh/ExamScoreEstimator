from flask import Flask, request, render_template, redirect, jsonify, url_for
import joblib
import numpy as np

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Load ML model
model = joblib.load('exam_score_estimator_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if request.is_json:
            data = request.get_json(force=True)
            print("Received JSON:", data)

            previous_scores = float(data.get('previous_scores', 0))
            study_time = float(data.get('study_time', 0))
            class_participation = float(data.get('class_participation', 0))

            features = np.array([[previous_scores, study_time, class_participation]])
            predicted_score = int(round(float(model.predict(features)[0])))
            predicted_score = max(0, min(predicted_score, 100))
            print("Predicted score:", predicted_score, type(predicted_score))

            return jsonify(predicted_score=predicted_score)

        else:
            previous_scores = float(request.form['previous_scores'])
            study_time = float(request.form['study_time'])
            class_participation = float(request.form['class_participation'])

            features = np.array([[previous_scores, study_time, class_participation]])
            predicted_score = round(float(model.predict(features)[0]), 2)
            predicted_score = max(0, min(predicted_score, 100))
            print("Predicted score:", predicted_score)

            return redirect(url_for('result', score=predicted_score))

    except Exception as e:
        print("Prediction error:", str(e))
        return jsonify(error="Prediction failed. Details: " + str(e)), 500

@app.route('/result')
def result():
    score = request.args.get('score')
    try:
        score = round(float(score), 2) if score else None
    except ValueError:
        score = None
    return render_template('result.html', predicted_score=score)

if __name__ == '__main__':
    app.run(debug=True)
