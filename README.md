# Priyansh-Srivastava

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Dataset create karna
data = {'Hours': [1,2,3,4,5,6,7,8,9,10],
        'Marks': [20,25,35,40,50,55,65,70,85,95]}

df = pd.DataFrame(data)
print(df)

# Input aur output select karna
X = df[['Hours']]
y = df['Marks']

# Linear Regression model train karna
model = LinearRegression()
model.fit(X, y)

# Marks predict karna
pred = model.predict(X)
print("Predicted Marks:", pred)

# Model ki performance check karna
print("MAE:", mean_absolute_error(y, pred))
print("MSE:", mean_squared_error(y, pred))
print("RMSE:", np.sqrt(mean_squared_error(y, pred)))
print("R2 Score:", r2_score(y, pred))

# Actual marks aur regression line ka graph banana
plt.scatter(X, y, label="Actual Marks")
plt.plot(X, pred, color='red', label="Regression Line")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Student Marks Prediction")
plt.legend()
plt.show()

