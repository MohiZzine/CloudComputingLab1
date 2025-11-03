from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the trained model
with open('car_price_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load the scaler
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Load label encoders
with open('label_encoders.pkl', 'rb') as f:
    label_encoders = pickle.load(f)

# Load feature names
with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

# Load categorical values for dropdown menus
with open('categorical_values.pkl', 'rb') as f:
    categorical_values = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html', categorical_values=categorical_values)

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Get form data
            levy = float(request.form['levy'])
            manufacturer = request.form['manufacturer']
            prod_year = int(request.form['prod_year'])
            category = request.form['category']
            leather_interior = request.form['leather_interior']
            fuel_type = request.form['fuel_type']
            engine_volume = float(request.form['engine_volume'])
            mileage = float(request.form['mileage'])
            cylinders = float(request.form['cylinders'])
            gear_box_type = request.form['gear_box_type']
            airbags = int(request.form['airbags'])
            
            # Encode categorical variables
            manufacturer_encoded = label_encoders['Manufacturer'].transform([manufacturer])[0]
            category_encoded = label_encoders['Category'].transform([category])[0]
            leather_encoded = label_encoders['Leather interior'].transform([leather_interior])[0]
            fuel_encoded = label_encoders['Fuel type'].transform([fuel_type])[0]
            gear_encoded = label_encoders['Gear box type'].transform([gear_box_type])[0]
            
            # Create feature array in the correct order
            features = np.array([[
                levy,
                manufacturer_encoded,
                prod_year,
                category_encoded,
                leather_encoded,
                fuel_encoded,
                engine_volume,
                mileage,
                cylinders,
                gear_encoded,
                airbags
            ]])
            
            # Scale features
            features_scaled = scaler.transform(features)
            
            # Make prediction
            prediction = model.predict(features_scaled)[0]
            
            # Create input summary for display
            input_data = {
                'Levy': f"${levy:.2f}",
                'Manufacturer': manufacturer,
                'Production Year': prod_year,
                'Category': category,
                'Leather Interior': leather_interior,
                'Fuel Type': fuel_type,
                'Engine Volume': f"{engine_volume}L",
                'Mileage': f"{mileage:,.0f} km",
                'Cylinders': cylinders,
                'Gear Box Type': gear_box_type,
                'Airbags': airbags
            }
            
            return render_template('result.html', 
                                   prediction=prediction, 
                                   input_data=input_data)
        
        except Exception as e:
            error_message = f"Error: {str(e)}"
            return render_template('index.html', 
                                   error=error_message, 
                                   categorical_values=categorical_values)

if __name__ == '__main__':
    app.run(debug=True)