import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

st.title("The Mathematics of Multiple Regression")

# 1. Data Generation
np.random.seed(42)
n_samples = 120
size = np.random.normal(2000, 500, n_samples) 
quality = np.random.uniform(1, 10, n_samples)
# Underlying relationship
price = 50000 + (155 * size) + (18000 * quality) + np.random.normal(0, 12000, n_samples)

df = pd.DataFrame({'Size': size, 'Quality': quality, 'Price': price})

# 2. Sidebar selection
selection = st.sidebar.radio(
    "Choose your Model Configuration:",
    ("Model 1: Size Only", "Model 2: Quality Only", "Model 3: Size + Quality")
)

# 3. Modeling Logic
if selection == "Model 1: Size Only":
    X, label, eq_format = df[['Size']], "Size", "Price = \\beta_0 + \\beta_1(Size)"
elif selection == "Model 2: Quality Only":
    X, label, eq_format = df[['Quality']], "Quality", "Price = \\beta_0 + \\beta_1(Quality)"
else:
    X, label, eq_format = df[['Size', 'Quality']], "Both", "Price = \\beta_0 + \\beta_1(Size) + \\beta_2(Quality)"

model = LinearRegression()
model.fit(X, df['Price'])
y_pred = model.predict(X)

# 4. Metrics
r2 = r2_score(df['Price'], y_pred)
sse = np.sum((df['Price'] - y_pred)**2)

# 5. Display the Equation
st.subheader("The Prediction Equation")
if selection == "Model 3: Size + Quality":
    # Multi-variable equation
    st.latex(f"\\widehat{{y}} = {model.intercept_:,.2f} + {model.coef_[0]:,.2f}(x_1) + {model.coef_[1]:,.2f}(x_2)")
    st.write(f"*Where $x_1$ is Size and $x_2$ is Quality.*")
else:
    # Simple linear equation
    st.latex(f"\\widehat{{y}} = {model.intercept_:,.2f} + {model.coef_[0]:,.2f}(x_1)")

# 6. Performance Dashboard
col1, col2 = st.columns(2)
col1.metric("R-Squared", f"{r2:.4f}")
col2.metric("SSE", f"{sse:,.0f}")

# 7. Visualizing the Fit
fig, ax = plt.subplots()
if selection != "Model 3: Size + Quality":
    ax.scatter(X, df['Price'], alpha=0.5, color='teal')
    ax.plot(X, y_pred, color='red', label='Regression Line')
    ax.set_xlabel(label)
else:
    ax.scatter(df['Price'], y_pred, alpha=0.5, color='purple')
    ax.plot([df['Price'].min(), df['Price'].max()], [df['Price'].min(), df['Price'].max()], 'k--')
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")

ax.set_ylabel("Price ($)")
st.pyplot(fig)
