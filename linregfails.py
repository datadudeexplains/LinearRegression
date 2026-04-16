import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

st.title("Visualizing Model Misspecification")
st.markdown("""
When data follows a curve, a straight line isn't just slightly off—it's **fundamentally the wrong shape.** This app shows a pronounced quadratic bend to highlight how linear metrics fail.
""")

# 1. Sidebar Control
relationship_type = st.sidebar.radio(
    "Select the Data Relationship:",
    ("Strictly Linear", "Sharp Quadratic Bend")
)

# 2. Generate Data (120 points)
np.random.seed(42)
x = np.linspace(0, 10, 120)

if relationship_type == "Strictly Linear":
    # y = 2x + noise
    y = 2 * x + np.random.normal(0, 1.5, 120)
    description = "Linear Relationship: The model fits the data naturally."
else:
    # Sharp bend: y = 0.5x for x < 5; y = 4*(x-5)^2 + 2.5 for x >= 5
    # Increasing the multiplier (4) makes the U-shape much more pronounced
    y = np.where(x < 5, 
                 0.5 * x, 
                 4.0 * (x - 5)**2 + 2.5)
    y += np.random.normal(0, 3, 120) # Slightly more noise for realism
    description = "Non-Linear Relationship: The data 'accelerates' upward, leaving the line behind."

# 3. Fit the Linear Model
model = LinearRegression()
x_reshaped = x.reshape(-1, 1)
model.fit(x_reshaped, y)
y_pred = model.predict(x_reshaped)

# 4. Calculate Metrics
r2 = r2_score(y, y_pred)
mse = mean_squared_error(y, y_pred)
see = np.sqrt(mse)

# 5. Plotting
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(x, y, color='teal', alpha=0.4, label='Data Points')
ax.plot(x, y_pred, color='red', linestyle='--', linewidth=3, label='Best Fit Linear Line')

ax.set_xlabel("X (Independent Variable)")
ax.set_ylabel("Y (Dependent Variable)")
ax.set_title(f"Linear Model vs. {relationship_type}")
ax.legend()
ax.grid(True, alpha=0.2)

st.pyplot(fig)

# 6. Metrics Dashboard
c1, c2 = st.columns(2)
c1.metric("R-Squared ($R^2$)", f"{r2:.4f}")
c2.metric("Standard Error (SEE)", f"{see:.4f}")

# 7. Educational Insight
st.warning(f"**Observation:** {description}")
st.write("""
### Why the Line Fails:
* **The Gap**: Look at the "tails" and the "middle" of the graph. In the quadratic version, the line is consistently above the data in some places and far below it in others.
* **SEE Inflation**: Because the squared distance to the outliers at the far right is so high, the **SEE** will be much larger than in the linear version.
* **Misleading Slope**: The line tries to average out the flat start and the steep finish, resulting in a slope that doesn't accurately represent either part of the data.
""")
