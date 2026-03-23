import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew

st.set_page_config(page_title="CLT Dashboard", layout="wide")

st.title("📊 Central Limit Theorem (CLT) Dashboard")

# -----------------------------
# Sidebar Controls
# -----------------------------
st.sidebar.header("⚙️ Controls")

data_source = st.sidebar.radio(
    "Select Data Source",
    ["Generated Income Data", "Upload CSV"]
)

num_samples = st.sidebar.slider("Number of Samples", 10, 500, 100)
sample_size = st.sidebar.slider("Sample Size", 5, 500, 50)

# -----------------------------
# Data Handling
# -----------------------------
if data_source == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.subheader("📄 Dataset Preview")
        st.write(df.head())

        column = st.selectbox("Select Column for CLT", df.columns)
        data = df[column].dropna()

        # Check numeric
        if not np.issubdtype(data.dtype, np.number):
            st.error("❌ Please select a numeric column.")
            st.stop()

    else:
        st.warning("⚠️ Please upload a CSV file.")
        st.stop()

else:
    data_size = st.sidebar.slider("Dataset Size", 1000, 100000, 10000)

    np.random.seed(42)
    data = np.random.lognormal(mean=10, sigma=1, size=data_size)

    df = pd.DataFrame({"Income": data})
    column = "Income"

# -----------------------------
# Data Summary
# -----------------------------
st.subheader("📊 Data Summary")
st.write(pd.Series(data).describe())

# -----------------------------
# Original Distribution
# -----------------------------
st.subheader("📉 Original Distribution")

fig1, ax1 = plt.subplots()
sns.histplot(data, bins=50, kde=True, ax=ax1)
ax1.set_title(f"Skewness: {skew(data):.2f}")
st.pyplot(fig1)

# -----------------------------
# Sampling
# -----------------------------
sample_means = []

st.subheader("📦 Sample Distributions")

fig2, ax2 = plt.subplots()

for i in range(num_samples):
    sample = np.random.choice(data, size=sample_size)
    sample_means.append(np.mean(sample))

    if i < 10:
        sns.kdeplot(sample, ax=ax2, alpha=0.3)

ax2.set_title("Sample Distributions (First 10)")
st.pyplot(fig2)

# -----------------------------
# CLT Result
# -----------------------------
st.subheader("📊 Sampling Distribution of Mean (CLT)")

fig3, ax3 = plt.subplots()
sns.histplot(sample_means, bins=30, kde=True, ax=ax3)
ax3.set_title(f"Skewness: {skew(sample_means):.2f}")
st.pyplot(fig3)

# -----------------------------
# Insights
# -----------------------------
st.subheader("🧠 Insights")

st.write(f"""
- Original Data Skewness: **{skew(data):.2f}**
- Sampling Distribution Skewness: **{skew(sample_means):.2f}**

👉 Even if the original data is skewed,  
👉 the sampling distribution becomes approximately normal.

✅ This demonstrates the Central Limit Theorem.
""")