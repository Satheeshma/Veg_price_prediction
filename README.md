# Vegetable Price Prediction web app

This is a Machine Learning web application built to predict future vegetable prices based on historical data.

## Project Structure

- `main.py`: The FastAPI backend server. It serves the frontend assets and handles API requests.
- `app1.py`: Contains the machine learning logic. It uses XGBoost to train a model on the historical dataset and make price predictions. 
- `index.html`: The frontend user interface for the application.
- `vegetable_prices_3years.csv`: The historical dataset used for training the model.

## Features
- **Price Prediction**: Predicts future prices of various vegetables using an XGBoost regression model.
- **Historical Data**: Users can also input past dates to retrieve historical prices.
- **Model Accuracy**: Calculates and returns the R² score of the trained model to indicate prediction confidence.

## Technologies Used

- **Backend**: FastAPI, Python
- **Machine Learning**: XGBoost, Scikit-learn (MinMaxScaler), Pandas, NumPy
- **Frontend**: HTML, CSS, JavaScript

## How to Run

1.  **Install Dependencies**: Make sure you have the required libraries installed in your Python environment.
    ```bash
    pip install fastapi uvicorn pandas numpy scikit-learn xgboost
    ```

2.  **Run the Server**: Start the FastAPI ASGI server using `uvicorn`. Execute the following command in the project directory:
    ```bash
    uvicorn main:app --reload
    ```

3.  **Access the Application**: Open your web browser and navigate to `http://127.0.0.1:8000`.

## API Endpoints

- `GET /`: Serves the main `index.html` page.
- `GET /vegetables`: Returns a list of available vegetables from the dataset.
- `POST /data`: Accepts a JSON payload with `product` and `date`, and returns the predicted `Price` and model `Accuracy`.
