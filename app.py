from flask import Flask, request, jsonify
import mlflow.pyfunc
import numpy as np

# Load the model from MLflow Model Registry (Production stage)
model = mlflow.pyfunc.load_model("models:/IrisClassifier/Production")

# Create Flask app
app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from request
        data = request.get_json()
        
        # Extract features from JSON (expecting a list of 4 features)
        features = data.get('features')
        if not features or len(features) != 4:
            return jsonify({'error': 'Invalid input. Provide "features" as a list of 4 numerical values.'}), 400
        
        # Convert to numpy array and reshape for prediction
        input_data = np.array(features).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(input_data)
        
        # Get the predicted class (assuming it's an integer for Iris classes)
        predicted_class = int(prediction[0])
        
        # Return the prediction as JSON
        return jsonify({'prediction': predicted_class})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)