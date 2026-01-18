import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, nct

# --- Page Configuration ---
st.set_page_config(page_title="Variable Sampling Plan Generator", layout="wide")

st.title("Variable Sampling Plan Designer")
st.markdown("""
This tool designs variable sampling plans for Normal and Non-Normal distributions using the **k-method**. 
It calculates the most efficient sample size ($n$) and acceptance constant ($k$) to meet your Confidence and Reliability requirements.
""")

# --- Sidebar Inputs ---
st.sidebar.header("1. Distribution Settings")
dist_type = st.sidebar.selectbox("Distribution Type", ["Normal", "Weibull", "Lognormal"])

# Dynamic inputs based on distribution
if dist_type == "Normal":
    st.sidebar.info("Assumes data is already normally distributed.")
    shape_param = None
elif dist_type == "Weibull":
    st.sidebar.markdown("**Weibull Parameters**")
    shape_param = st.sidebar.number_input("Shape Parameter (Beta)", value=2.0, min_value=0.1, step=0.1)
    st.sidebar.caption("Data will be transformed to Normal using Z = inv_norm(Weibull_CDF(x))")
elif dist_type == "Lognormal":
    st.sidebar.markdown("**Lognormal Parameters**")
    shape_param = st.sidebar.number_input("Shape Parameter (Sigma of log)", value=0.5, min_value=0.01, step=0.1)

st.sidebar.header("2. Risk Requirements")
reliability = st.sidebar.slider("Reliability Target (%)", 80.0, 99.9, 95.0, step=0.1) / 100.0
confidence = st.sidebar.slider("Confidence Level (%)", 80.0, 99.9, 95.0, step=0.1) / 100.0

st.sidebar.header("3. Process & Cost")
ppk_est = st.sidebar.number_input("Est. Process Capability (Ppk)", value=1.33, step=0.01)
unit_cost = st.sidebar.number_input("Cost per Sample ($)", value=100)

# --- Calculation Logic ---

def calculate_k(n, p_target, p_acceptance):
    """
    Calculates k-factor (Wallis approximation) to satisfy Consumer Risk.
    p_target: Defect rate at RQL (1 - Reliability)
    p_acceptance: Probability of accepting RQL (1 - Confidence)
    """
    z_p = norm.ppf(1 - p_target)
    z_pa = norm.ppf(p_acceptance)
    denom = 1.0/n + (z_p**2)/(2*(n-1))
    k = (z_p - z_pa * np.sqrt(denom))
    return max(0, k)

def get_sampling_options(reliability, confidence, ppk, cost):
    p_rql = 1.0 - reliability
    beta = 1.0 - confidence
    
    options = []
    
    # Process Z-score (Good quality level)
    # Ppk = Z_min / 3
    z_quality = 3 * ppk
    
    for n in range(3, 100):
        # 1. Calculate k required to protect the Consumer (meet Reliability/Confidence)
        k = calculate_k(n, p_rql, beta)
        
        # 2. Calculate Producer's Risk (Probability of Accepting Good Lots)
        # We use the non-central t approximation for P(accept)
        # delta (non-centrality) = z_quality * sqrt(n)
        # We approximate using normal shift:
        z_accept_limit = (z_quality - k) / np.sqrt(1.0/n + (k**2)/(2*(n-1)))
        p_accept = norm.cdf(z_accept_limit)
        
        if p_accept > 0.70: # Filter out plans that reject good lots too often
            options.append({
                "Sample Size (n)": int(n),
                "k-factor": round(k, 3),
                "Est. P(accept)": round(p_accept, 4),
                "Total Cost ($)": int(n * cost)
            })
            
    return pd.DataFrame(options)

# --- Main Interface ---

# 1. Run Calculations
df_options = get_sampling_options(reliability, confidence, ppk_est, unit_cost)

if df_options.empty:
    st.error("No suitable plan found. Your Process Capability (Ppk) may be too low for the required Reliability. Try improving Ppk or increasing sample size range.")
    st.stop()

# Suggest Best Plan (Lowest n with P(accept) > 95% if possible, else > 90%)
best_plan = df_options[df_options["Est. P(accept)"] >= 0.95]
if best_plan.empty:
    best_plan = df_options[df_options["Est. P(accept)"] >= 0.90]
if best_plan.empty:
    best_plan = df_options.head(1)
    
suggested_n = best_plan.iloc[0]["Sample Size (n)"]
suggested_k = best_plan.iloc[0]["k-factor"]

# 2. Display Results
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Suggested Plan")
    st.metric(label="Sample Size (n)", value=f"{suggested_n}")
    st.metric(label="Acceptance Constant (k)", value=f"{suggested_k}")
    st.caption(f"Reason: Lowest cost option maintaining >{best_plan.iloc[0]['Est. P(accept)']:.1%} probability of acceptance for Ppk {ppk_est}.")

    st.markdown("### Manual Override")
    user_n = st.number_input("Override Sample Size (n)", min_value=3, max_value=200, value=int(suggested_n))
    
    # Recalculate k for user_n
    p_rql = 1.0 - reliability
    beta = 1.0 - confidence
    user_k = calculate_k(user_n, p_rql, beta)
    st.write(f"**Resulting k-factor for n={user_n}: {user_k:.3f}**")

with col2:
    st.subheader("Plan Options")
    st.dataframe(df_options.head(10).style.format({"Est. P(accept)": "{:.2%}"}), height=300)

# 3. OC Curve Visualization
st.divider()
st.subheader("Operating Characteristic (OC) Curve")

def plot_oc_curve(n, k, reliability, beta, ppk):
    p_defectives = np.linspace(0.001, 0.25, 200) # 0.1% to 25%
    probs_accept = []
    
    for p in p_defectives:
        z_p = norm.ppf(1-p)
        # Approximate P(accept)
        denom = np.sqrt(1.0/n + (k**2)/(2*(n-1)))
        z_stat = (z_p - k) / denom
        probs_accept.append(norm.cdf(z_stat))
        
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(p_defectives * 100, probs_accept, lw=3, label=f'Plan (n={n}, k={k:.2f})')
    
    # RQL Line
    rql_percent = (1 - reliability) * 100
    ax.axvline(x=rql_percent, color='red', linestyle='--', label=f'RQL ({rql_percent:.1%} Defective)')
    ax.axhline(y=beta, color='red', linestyle=':', label=f'Consumer Risk ({beta:.0%})')
    
    # Process Point
    process_defect_rate = (1 - norm.cdf(3 * ppk)) * 100
    ax.plot(process_defect_rate, 1.0, 'go', markersize=10, label=f'Current Process (Ppk {ppk})')
    
    ax.set_xlabel("Actual Percent Defective in Lot (%)")
    ax.set_ylabel("Probability of Acceptance")
    ax.set_title("Probability of Accepting the Lot vs. Defect Rate")
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    return fig

# Plot using either Suggested or Overridden values
final_n = user_n if user_n != suggested_n else suggested_n
final_k = user_k if user_n != suggested_n else suggested_k

st.pyplot(plot_oc_curve(final_n, final_k, reliability, confidence, ppk_est))

# 4. Weibull Transformation Note (Conditional)
if dist_type == "Weibull":
    st.info(f"""
    **Weibull Transformation Note:** Since you selected Weibull (Shape={shape_param}), you must transform your raw data points ($x$) 
    before calculating the mean and standard deviation.
    
    Formula: $Z = \\Phi^{{-1}}(1 - e^{{-(x/\\eta)^{{{shape_param}}}}})$
    
    Compare the mean of these $Z$ values against the $k$-factor {final_k:.3f}.
    """)