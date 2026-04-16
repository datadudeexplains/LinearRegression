import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Sigmoid Function Definition
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

st.title("The Logistic Regression Pipeline")
st.markdown("""
This app breaks down Logistic Regression into its two fundamental stages. 
We use it for **Binary Classification**—deciding if a data point belongs to **Class 0** or **Class 1**.
""")

# 1. Generate Binary Data
np.random.seed(42)
n_samples = 100
x = np.linspace(-10, 10, n_samples)
# True probability curve for data generation
true_prob = sigmoid(0.8 * x + np.random.normal(0, 1, n_samples))
y = (true_prob > 0.5).astype(int)

# 2. Sidebar Controls
st.sidebar.header("Model Parameters")
st.sidebar.write("Adjust the weights of the linear equation below:")
beta0 = st.sidebar.slider("Intercept (β₀)", -5.0, 5.0, 0.0)
beta1 = st.sidebar.slider("Slope (β₁)", 0.1, 2.0, 0.8)

# 3. Calculations
z = beta0 + beta1 * x  # The Linear Score
y_hat = sigmoid(z)      # The Squeezed Probability

# --- STAGE 1: THE LINEAR STEP ---
st.header("Stage 1: The Linear Score ($z$)")
st.write("""
First, we calculate a 'raw score' using a standard linear equation. 
This score represents the **log-odds** of the event occurring. 
It can be any number from negative infinity to positive infinity.
""")

fig1, ax1 = plt.subplots(figsize=(8, 3))
ax1.plot(x, z, color='orange', label=f'z = {beta0} + {beta1}x')
ax1.axhline(0, color='black', lw=1, linestyle='--')
ax1.set_ylabel("Linear Score (z)")
ax1.set_xlabel("Input Feature (x)")
ax1.legend()
st.pyplot(fig1)

# --- STAGE 2: THE ACTIVATION STEP ---
st.header("Stage 2: The Sigmoid 'Squeeze'")
st.write(f"""
Next, we pass the score ($z$) through the **Sigmoid Function**. 
This 'squeezes' the infinite linear line into an S-shaped curve restricted between **0 and 1**. 
This output is interpreted as the **Probability ($P$)**.
""")

st.latex(r"P = \sigma(z) = \frac{1}{1 + e^{-z}}")

fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.scatter(x, y, color='teal', alpha=0.4, label='Actual Data (0 or 1)')
ax2.plot(x, y_hat, color='magenta', linewidth=3, label='Predicted Probability')
ax2.axhline(0.5, color='black', linestyle=':', label='Decision Threshold')
ax2.set_ylabel("Probability")
ax2.set_xlabel("Input Feature (x)")
ax2.legend()
st.pyplot(fig2)

# --- EVALUATION SECTION ---
st.divider()
st.header("Model Evaluation & Logic")

# Calculate Log-Loss
epsilon = 1e-15
log_loss = -np.mean(y * np.log(y_hat + epsilon) + (1 - y) * np.log(1 - y_hat + epsilon))

# Calculate Accuracy
predictions = (y_hat > 0.5).astype(int)
accuracy = np.mean(predictions == y)

c1, c2 = st.columns(2)
c1.metric("Accuracy", f"{accuracy * 100:.1f}%")
c2.metric("Log-Loss", f"{log_loss:.4f}")

with st.expander("Expand Explanation of Metrics"):
    st.markdown("""
    ### Why use Log-Loss instead of SSE?
    In Linear Regression, we use **SSE** (Sum of Squared Errors). However, in classification, we care about how "confident" the model is.
    
    * **Log-Loss** (Cross-Entropy) punishes the model more heavily if it is 'confident but wrong.' For example, predicting a 99% probability for Class 1 when the answer is Class 0 results in a very high Log-Loss.
    * **The Threshold**: By default, we use **0.5** as the cutoff. If the Sigmoid output is $\geq 0.5$, we predict Class 1.
    
    ### How to read the parameters:
    * **Intercept ($\\beta_0$)**: Shifts the entire S-curve left or right. It determines the 'starting point' of the decision.
    * **Slope ($\\beta_1$)**: Determines the 'steepness' of the curve. A high slope means the model makes very sharp, confident transitions between classes.
    """)
