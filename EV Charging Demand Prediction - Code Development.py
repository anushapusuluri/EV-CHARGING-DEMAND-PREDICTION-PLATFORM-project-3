import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
#2. Generate Synthetic Dataset
# Simulate hourly demand data for 30 days
np.random.seed(42)
days = 30
hours_per_day = 24
data = {
 'Timestamp': pd.date_range(start='2025-01-01', periods=days * hours_per_day, freq='H'),
 'Station_ID': ['Station_01'] * days * hours_per_day,
}
df = pd.DataFrame(data)
df['Hour'] = df['Timestamp'].dt.hour
df['Day_of_Week'] = df['Timestamp'].dt.dayofweek
# Simulate charging demand (kWh) with peaks during morning/evening
df['Charging_Demand'] = (
 5 + 3 * np.sin(df['Hour'] * np.pi / 12) + np.random.normal(0, 0.5, size=len(df))
).round(2)
df['Charging_Demand'] = df['Charging_Demand'].clip(lower=0)
#3. Preprocess Data
# Encode Station_ID
df['Station_ID_Encoded'] = df['Station_ID'].astype('category').cat.codes
# Features and target
X = df[['Hour', 'Day_of_Week', 'Station_ID_Encoded']]
y = df['Charging_Demand']
# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
#4. Train XGBoost Regressor
model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=0)
model.fit(X_train, y_train)
# Predict
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error (MAE): {mae:.2f} kWh")
#5. Visualize Predictions
plt.figure(figsize=(10,5))
plt.scatter(range(len(y_test)), y_test, label='Actual', alpha=0.7)
plt.scatter(range(len(y_pred)), y_pred, label='Predicted', alpha=0.7)
plt.title('Actual vs Predicted Charging Demand')
plt.ylabel('Charging Demand (kWh)')
plt.legend()
plt.tight_layout()
plt.show()

