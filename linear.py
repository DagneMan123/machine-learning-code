import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. የቤቶች ዴታሴት (House Price Dataset) መፍጠር
data = {
    'Area_sqft': [500, 800, 1200, 1500, 2000, 2200, 2500, 3000, 3500, 4000], # የቤቱ ስፋት በካሬ ፊት
    'Bedrooms': [1, 2, 2, 3, 3, 4, 4, 5, 5, 5],                          # የመኝታ ቤቶች ብዛት
    'Age_years': [10, 5, 8, 2, 6, 1, 4, 3, 2, 0],                         # ቤቱ ከተሰራ ስንት ዓመቱ ነው
    'Price': [50000, 75000, 110000, 150000, 210000, 240000, 280000, 350000, 400000, 480000] # የቤቱ ዋጋ ($)
}

df = pd.DataFrame(data)
print("--- የዴታው መጀመሪያ (Head) ---")
print(df.head(), "\n")

# 2. X (Features) እና y (Target) መለየት
# የቤቱን ዋጋ (Price) ለመተንበይ ስፋቱን፣ የመኝታ ቤቱን ብዛት እና እድሜውን እንደ ግብአት (Input) እንወስዳለን
X = df[['Area_sqft', 'Bedrooms', 'Age_years']]
y = df['Price']

# 3. ዴታውን ለስልጠና (Training) እና ለፈተና (Testing) መክፈል
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. የ Linear Regression ሞዴል መፍጠር እና ማሰልጠን
model = LinearRegression()
model.fit(X_train, y_train)

# 5. በ Testing ዴታ ላይ ትንበያ መስራት
y_pred = model.predict(X_test)
print("Predicted Prices for Test Set:", y_pred)

# 6. የሞዴሉን ጥራት መለካት (Evaluation Metrics)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n--- የሞዴሉ ውጤቶች (Evaluation Metrics) ---")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R2 Score:", r2)

# 7. አዲስ ቤት ዋጋ መተንበይ (Prediction for New House)
# (ለምሳሌ: ስፋቱ 2800 sqft, 4 መኝታ ቤት ያለው, እና የ 3 ዓመት እድሜ ያለው ቤት)
new_house = pd.DataFrame({
    'Area_sqft': [2800],
    'Bedrooms': [4],
    'Age_years': [3]
})

predicted_price = model.predict(new_house)
print(f"\n ለአዲሱ ቤት የተገመተው ዋጋ (Predicted Price): ${predicted_price[0]:,.2f}")

# 8. በግራፍ ማሳየት (Actual Vs Predicted)
plt.scatter(y_test, y_pred, color='blue', edgecolor='black')
plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title("Actual vs Predicted House Prices")
plt.grid(True)
plt.show()