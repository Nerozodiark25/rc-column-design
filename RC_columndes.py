import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(layout="wide")
st.title("Interactive P-M Diagram & Slenderness Engine")
st.write("Comprehensive Column Verification per SNI 2847:2019 / ACI 318-19 guidelines.")

# --- Sidebar Configuration Panels ---
st.sidebar.header("1. Cross-Section & Materials")
b = st.sidebar.slider("Width b (mm)", 100, 500, 120, step=10)
h = st.sidebar.slider("Depth h (mm)", 100, 500, 150, step=10)
f_c = st.sidebar.slider("Concrete Strength f'c (MPa)", 15, 60, 20)
f_y = st.sidebar.slider("Steel Yield fy (MPa)", 240, 500, 280)

st.sidebar.header("2. Reinforcement Setup")
clear_cover = st.sidebar.number_input("Clear Concrete Cover (mm)", min_value=20, max_value=75, value=20, step=5)
d_stirrup = st.sidebar.selectbox("Stirrup/Tie Diameter (mm)", [8, 10, 12, 13, 16], index=0) # Index 0 defaults to 8mm

st.sidebar.markdown("**Top Layer Rebar**")
n_top = st.sidebar.number_input("Number of Top Bars", min_value=2, value=2, step=1)
d_top = st.sidebar.selectbox("Top Bar Diameter (mm)", [10, 12, 16, 19, 22, 25], index=1)
A_s1 = n_top * (np.pi * (d_top ** 2) / 4)

st.sidebar.markdown("**Bottom Layer Rebar**")
n_bot = st.sidebar.number_input("Number of Bottom Bars", min_value=2, value=2, step=1)
d_bot = st.sidebar.selectbox("Bottom Bar Diameter (mm)", [10, 12, 16, 19, 22, 25], index=1)
A_s2 = n_bot * (np.pi * (d_bot ** 2) / 4)

# Automatic depth driver geometry equations
d1 = clear_cover + d_stirrup + (d_top / 2.0)
d2 = h - (clear_cover + d_stirrup + (d_bot / 2.0))

st.sidebar.header("3. Structural System & Slenderness")
frame_type = st.sidebar.radio("Frame Stability Type", ["Braced (No-Sway)", "Unbraced (Sway)"])
l_u = st.sidebar.number_input("Unsupported Height lu (mm)", value=3000, step=500)

st.sidebar.header("4. Load Demand Combinations")
P_u_input = st.sidebar.number_input("Factored Axial Load Pu (kN)", value=15.0, step=5.0)
M_u_input = st.sidebar.number_input("Factored Moment Demand Mu (kNm)", value=1.0, step=0.5)

# --- Core Mechanics Execution Engine ---
E_s = 200000
beta_1 = 0.85 if f_c <= 28 else max(0.65, 0.85 - (0.05 * (f_c - 28) / 7))
h_2 = h / 2.0

# Calculate exact theoretical balanced neutral axis position to inject into array
eps_y = f_y / E_s
c_balanced = (0.003 / (0.003 + eps_y)) * d2

# Build the custom sweep array and merge the precise balanced point into it
c_values = np.linspace(15, h * 4, 400)
c_values = np.append(c_values, c_balanced)
c_values = np.sort(c_values) # Sort to maintain clean chronological rendering flow

points = []

# Pure Tension Anchor
P_n_ten = -f_y * (A_s1 + A_s2) / 1000.0
points.append({'P_n': P_n_ten, 'M_n': 0.0, 'phi_P_n': 0.9 * P_n_ten, 'phi_M_n': 0.0, 'is_bal_pt': False})

balanced_coordinates = {'P_n': 0.0, 'M_n': 0.0, 'phi_P_n': 0.0, 'phi_M_n': 0.0}

for c in c_values:
    a = min(beta_1 * c, h)
    C_c = 0.85 * f_c * a * b
    M_Cc = C_c * (h_2 - a / 2.0)
    
    eps_s1 = 0.003 * (c - d1) / c
    eps_s2 = 0.003 * (c - d2) / c
    
    f_s1 = np.clip(eps_s1 * E_s, -f_y, f_y)
    f_s2 = np.clip(eps_s2 * E_s, -f_y, f_y)
    
    F_s1 = A_s1 * (f_s1 - 0.85 * f_c) if c > d1 else A_s1 * f_s1
    F_s2 = A_s2 * f_s2
    
    P_n = (C_c + F_s1 + F_s2) / 1000.0
    M_n = (M_Cc + F_s1 * (h_2 - d1) + F_s2 * (h_2 - d2)) / 1000000.0
    
    eps_t = -eps_s2
    if eps_t <= eps_y:
        phi = 0.65
    elif eps_t >= 0.005:
        phi = 0.90
    else:
        phi = 0.65 + (0.90 - 0.65) * (eps_t - eps_y) / (0.005 - eps_y)
        
    is_bal = (c == c_balanced)
    pt_data = {'P_n': P_n, 'M_n': M_n, 'phi_P_n': phi * P_n, 'phi_M_n': phi * M_n, 'is_bal_pt': is_bal}
    points.append(pt_data)
    
    if is_bal:
        balanced_coordinates = pt_data

# Pure Compression Anchor
P_n_comp = (0.85 * f_c * ((b * h) - (A_s1 + A_s2)) + f_y * (A_s1 + A_s2)) / 1000.0
points.append({'P_n': P_n_comp, 'M_n': 0.0, 'phi_P_n': 0.65 * P_n_comp, 'phi_M_n': 0.0, 'is_bal_pt': False})

df = pd.DataFrame(points)
df = df.sort_values(by=['P_n']).reset_index(drop=True)

# Calculate compression cap limit
phi_P_max = 0.80 * 0.65 * P_n_comp

# Extract correct un-clipped balanced values for separate map tracing before clipping the curve
bal_m_nominal = balanced_coordinates['M_n']
bal_p_nominal = balanced_coordinates['P_n']
bal_m_factored = balanced_coordinates['phi_M_n']
bal_p_factored = min(balanced_coordinates['phi_P_n'], phi_P_max)

# Force the plotted design curve line to flatten perfectly at the maximum allowed cap limit
df['phi_P_n'] = df['phi_P_n'].clip(upper=phi_P_max)

# --- Slenderness Engineering Evaluator ---
r = 0.30 * h  # Radius of gyration along bending axis

if frame_type == "Braced (No-Sway)":
    k_factor = 1.0
    slenderness_limit = 34.0  
else:
    k_factor = 1.2
    slenderness_limit = 22.0  

slenderness_ratio = (k_factor * l_u) / r
is_slender = slenderness_ratio > slenderness_limit


# --- Capacity Boundary Validation Engine ---
def verify_capacity(m_demand, p_demand, data_frame, max_p_allowed):
    if p_demand > max_p_allowed:
        return False, "Exceeds maximum allowable axial compression limit restriction (0.80*phi*Pn)."
    if p_demand < data_frame['phi_P_n'].min():
        return False, "Exceeds pure design tension capacity boundary."
    
    phi_p_array = data_frame['phi_P_n'].values
    phi_m_array = data_frame['phi_M_n'].values
    max_allowable_m = np.interp(p_demand, phi_p_array, phi_m_array)
    
    if abs(m_demand) <= max_allowable_m:
        return True, f"Safe. Cross-section moment structural capacity at this load level is {max_allowable_m:.2f} kNm."
    else:
        return False, f"Overstressed! Moment demand exceeds capacity threshold ({max_allowable_m:.2f} kNm)."

is_safe, evaluation_msg = verify_capacity(M_u_input, P_u_input, df, phi_P_max)

# --- UI Grid Split Layout Rendering ---
col1, col2 = st.columns([3, 1])

with col1:
    fig = go.Figure()
    # Continuous lines plots
    fig.add_trace(go.Scatter(x=df['M_n'], y=df['P_n'], name="Nominal Curve (Pn-Mn)", line=dict(color='lightgray', dash='dash')))
    fig.add_trace(go.Scatter(x=df['phi_M_n'], y=df['phi_P_n'], name="Design Curve", line=dict(color='darkred', width=3)))
    
    # Highlighted Balanced Points
    fig.add_trace(go.Scatter(x=[bal_m_nominal], y=[bal_p_nominal], name="Nominal Balanced Point",
                             marker=dict(color='gray', size=12, symbol='star-open')))
    fig.add_trace(go.Scatter(x=[bal_m_factored], y=[bal_p_factored], name="Factored Balanced Point",
                             marker=dict(color='green', size=14, symbol='star')))
    
    # Load Demand marker plot
    fig.add_trace(go.Scatter(x=[M_u_input], y=[P_u_input], name="Load Demand (Mu, Pu)", 
                             marker=dict(color='blue' if is_safe else 'orange', size=14, symbol='diamond')))
    
    fig.update_layout(xaxis_title="Bending Moment M_u (kNm)", yaxis_title="Axial Load P_u (kN)", height=600, legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Live Status Checking Verification")
    if is_safe:
        st.success("🟢 PASS: Section is Safe")
    else:
        st.error("🔴 FAIL: Section Overstressed")
        
    st.metric("Max Code Allowed Compression Cap (phi Pn,max)", f"{phi_P_max:.1f} kN")
    
    st.markdown("### Exact Balanced Coordinates")
    st.write(f"**Nominal Pn:** {bal_p_nominal:.2f} kN")
    st.write(f"**Nominal Mn:** {bal_m_nominal:.2f} kNm")
    st.write(f"**Factored φPn:** {bal_p_factored:.2f} kN")
    st.write(f"**Factored φMn:** {bal_m_factored:.2f} kNm")
    
    st.markdown("### Slenderness Diagnostics Report")
    st.write(f"**Structural Setup Mode:** {frame_type}")
    st.write(f"**Assumed k-factor:** {k_factor}")
    st.write(f"**Computed Slenderness (kl_u/r):** {slenderness_ratio:.2f}")
    st.write(f"**Code Slenderness Limit Threshold:** {slenderness_limit:.1f}")
    
    if is_slender:
        st.warning("⚠️ Column is SLENDER. Moment amplification required.")
    else:
        st.success("✅ Column is SHORT. Slenderness effects can be neglected.")
        
    st.write("---")
    st.write(f"**Calculated Geometric Boundaries Data:**")
    st.write(f"* d' (Top spacing center) = **{d1:.1f} mm**")
    st.write(f"* d (Bottom spacing center) = **{d2:.1f} mm**")
    st.caption(f"Analysis Note: {evaluation_msg}")
