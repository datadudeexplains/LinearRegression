import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Set up page title and intro
st.title("The Impact of Outliers on Linear Regression")
st.markdown("""
This app visualizes how outliers can skew a linear relationship. 
- **Blue Points**: Regular data following a linear trend.
- **Red Points**: Outliers (25% of the data).
- **Metric $R^2$**: How well the line explains the data.
- **SEE**: The average distance between the data points and the regression line.
""")

# 1. Generate the Data
np.random.seed(42)
n_total = 120
n_outliers = int(0.25 * n_total)
n_regular = n_total - n_outliers

# Regular data with a linear relationship: y = 2x + noise
x_reg = np.linspace(0, 10, n_regular)
y_reg = 2 * x_reg + np.random.normal(0, 2, n_regular)

# Outliers: Random points far from the trend
x_out = np.random.uniform(0, 10, n_outliers)
y_out = np.random.uniform(30, 50, n_outliers) # Significantly higher than the trend

# Combine data for the "With Outliers" view
x_all = np.concatenate([x_reg, x_out]).reshape(-1, 1)
y_all = np.concatenate([y_reg, y_out])

# 2. Sidebar Controls
st.sidebar.header("Controls")
remove_outliers = st.sidebar.checkbox("Remove 25% Outliers", value=False)

# 3. Logic for filtering
if remove_outliers:
    x_plot, y_plot = x_reg.reshape(-1, 1), y_reg
    status = "Excluding Outliers"
else:
    x_plot, y_plot = x_all, y_all
    status = "Including Outliers"

# 4. Perform Linear Regression
model = LinearRegression()
model.fit(x_plot, y_plot)
y_pred = model.predict(x_plot)

# Calculate Metrics
r2 = r2_score(y_plot, y_pred)
mse = mean_squared_error(y_plot, y_pred)
see = np.sqrt(mse) # Standard Error of Estimate

# 5. Visualization
fig, ax = plt.subplots(figsize=(10, 6))

# Plot the points
if not remove_outliers:
    ax.scatter(x_out, y_out, color='red', alpha=0.6, label='Outliers (25%)')
ax.scatter(x_reg, y_reg, color='royalblue', alpha=0.6, label='Regular Data')

# Plot the regression line
ax.plot(x_plot, y_pred, color='darkorange', linewidth=3, label=f'Linear Fit ({status})')

ax.set_xlabel("Independent Variable (X)")
ax.set_ylabel("Dependent Variable (Y)")
ax.legend()
ax.grid(True, linestyle='--', alpha=0.7)

st.pyplot(fig)

# 6. Display Metrics
col1, col2 = st.columns(2)
col1.metric("R-Squared ($R^2$)", f"{r2:.4f}")
col2.metric("Standard Error (SEE)", f"{see:.4f}")

# 7. Educational Explanation
st.info(f"**Current Status: {status}**")
st.write("""
### Key Concepts for Students:
1. **R-Squared ($R^2$)**: Notice how this value increases when outliers are removed. Outliers add unexplained variance, which lowers the $R^2$.
2. **Standard Error of Estimate (SEE)**: This measures the typical 'miss' of the model. When outliers are present, the SEE shoots up because those points are very far from the line.
3. **Slope Tilt**: Watch how the angle of the orange line changes. Outliers "pull" the line toward them, potentially giving a misleading view of the true relationship.
""")
