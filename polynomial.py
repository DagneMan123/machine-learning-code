import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. የቤቶች ዴታሴት (House Price Dataset) መፍጠር
data = {
    'Area_sqft': [500, 800, 1200, 1500, 2000, 2200, 2500, 3000, 3500, 4000], 
    'Bedrooms': [1, 2, 2, 3, 3, 4, 4, 5, 5, 5],                          
    'Age_years': [10, 5, 8, 2, 6, 1, 4, 3, 2, 0],                         
    'Price': [50000, 75000, 110000, 150000, 210000, 240000, 280000, 350000, 400000, 480000] 
}

df = pd.DataFrame(data)

# 2. X (Features) እና y (Target) መለየት
X = df[['Area_sqft', 'Bedrooms', 'Age_years']]
y = df['Price']

# 3. ዴታውን ለስልጠና (Training) እና ለፈተና (Testing) መክፈል
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Polynomial Features መፍጠር (Degree = 2)
# ይህ ትእዛዝ መለኪቶቹን (Features) በካሬ (squared) እና በውጤት መልክ በማባዛት ኩርባ ቅርጽ እንዲይዙ ያደርጋል
poly_features = PolynomialFeatures(degree=2)
X_train_poly = poly_features.fit_transform(X_train)
X_test_poly = poly_features.transform(X_test)

# 5. የ Linear Regression ሞዴልን በ Polynomial ዴታ ላይ ማሰልጠን
model = LinearRegression()
model.fit(X_train_poly, y_train)

# 6. ትንበያ መስራት
y_pred = model.predict(X_test_poly)
print("Predicted Prices with Polynomial Regression:", y_pred)

# 7. የሞዴሉን ጥራት መለካት (Evaluation Metrics)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n--- Polynomial Regression Results ---")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R2 Score:", r2)

# 8. አዲስ ቤት ዋጋ መተንበይ (Prediction for New House)
new_house = pd.DataFrame({
    'Area_sqft': [2800],
    'Bedrooms': [4],
    'Age_years': [3]
})

# አዲሱንም መረጃ ልክ እንደ ስልጠናው ዴታ ወደ Polynomial መቀየር አለብን
new_house_poly = poly_features.transform(new_house)
predicted_price = model.predict(new_house_poly)

print(f"\n ለአዲሱ ቤት የተገመተው ዋጋ (Polynomial Predicted Price): ${predicted_price[0]:,.2f}")

# 9. በግራፍ ማሳየት (Actual vs Predicted)
plt.scatter(y_test, y_pred, color='green', edgecolor='black')
plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price (Polynomial)")
plt.title("Actual vs Predicted House Prices (Polynomial Regression)")
plt.grid(True)
plt.show()