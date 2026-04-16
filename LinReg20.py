import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Page Setup
st.title("Linear Regression: Balancing the Cloud")
st.markdown("""
In this version, outliers are distributed on **both sides** of the trend line. 
This makes them harder to spot visually but just as impactful on the statistical metrics.
""")

# 1. Generate Data (120 points total)
np.random.seed(42)
n_total = 120
n_outliers = int(0.20 * n_total) # Updated to 20%
n_regular = n_total - n_outliers

# Regular data: y = 2x + noise
x_reg = np.linspace(0, 10, n_regular)
y_reg = 2 * x_reg + np.random.normal(0, 1.5, n_regular)

# Outliers: Distributed on both sides
x_out = np.random.uniform(0, 10, n_outliers)
# Split outliers: half far above, half far below
y_out_high = np.random.uniform(25, 35, n_outliers // 2)
y_out_low = np.random.uniform(-15, -5, n_outliers - (n_outliers // 2))
y_out = np.concatenate([y_out_high, y_out_low])

# Combine for the "Total" dataset
x_all = np.concatenate([x_reg, x_out]).reshape(-1, 1)
y_all = np.concatenate([y_reg, y_out])

# 2. Sidebar Controls
st.sidebar.header("Data Filter")
remove_outliers = st.sidebar.checkbox("Remove 20% Outliers", value=False)

# 3. Toggle Logic
if remove_outliers:
    x_plot, y_plot = x_reg.reshape(-1, 1), y_reg
    status = "Clean Data"
else:
    x_plot, y_plot = x_all, y_all
    status = "Noisy Data (With Outliers)"

# 4. Regression Model
model = LinearRegression()
model.fit(x_plot, y_plot)
y_pred = model.predict(x_plot)

# Calculate Metrics
r2 = r2_score(y_plot, y_pred)
mse = mean_squared_error(y_plot, y_pred)
see = np.sqrt(mse) 

# 5. Plotting
fig, ax = plt.subplots(figsize=(10, 6))

# Use color coding to help students distinguish in "Noisy" mode
if not remove_outliers:
    ax.scatter(x_out, y_out, color='red', marker='x', label='Outliers (High & Low)')
ax.scatter(x_reg, y_reg, color='teal', alpha=0.5, label='Regular Data')

# Linear Fit
ax.plot(x_plot, y_pred, color='magenta', linewidth=2.5, label=f'Model Fit ({status})')

ax.set_ylim(-20, 40)
ax.set_xlabel("X (Feature)")
ax.set_ylabel("Y (Target)")
ax.legend()
ax.grid(True, alpha=0.3)

st.pyplot(fig)

# 6. Metrics Dashboard
c1, c2 = st.columns(2)
c1.metric("Coefficient of Determination ($R^2$)", f"{r2:.4f}")
c2.metric("Standard Error of Estimate (SEE)", f"{see:.4f}")

# 7. Step-by-Step Educational Guide
with st.expander("See Explanation of Steps"):
    st.write("""
    1. **Data Creation**: We generate a 'clean' linear base ($y = 2x$) and then manually inject 24 outlier points (20% of 120).
    2. **Outlier Distribution**: Unlike a 'biased' outlier set that only pulls the line up, this set pulls the line in different directions, which drastically increases the **SEE**.
    3. **Linear Fit**: The model tries to minimize the squared distances to all points. Because distances are squared, outliers have a disproportionately large influence on the line's position.
    4. **Metric Update**: By toggling the checkbox, you can see the 'Real' relationship hidden behind the noise. 
    """)
