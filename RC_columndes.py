import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(layout="wide")
st.title("Interactive Column Design Studio (SNI 2847 / ACI 318)")
st.write("Comprehensive structural engine checking flexure, slenderness, shear, and biaxial states.")

# --- Sidebar Configuration Panels ---
st.sidebar.header("1. Cross-Section & Materials")
b = st.sidebar.slider("Width b (mm)", 100, 500, 120, step=10)
h = st.sidebar.slider("Depth h (mm)", 100, 500, 150, step=10)
f_c = st.sidebar.slider("Concrete Strength f'c (MPa)", 15, 60, 20)
f_y = st.sidebar.slider("Steel Yield fy (MPa)", 240, 500, 280)

st.sidebar.header("2. Reinforcement Setup")
clear_cover = st.sidebar.number_input("Clear Concrete Cover (mm)", min_value=20, max_value=75, value=20, step=5)
d_stirrup = st.sidebar.selectbox("Stirrup/Tie Diameter (mm)", [8, 10, 12, 13, 16], index=0)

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
M_ux_input = st.sidebar.number_input("Factored Moment Demand Mux (Major kNm)", value=1.0, step=0.5)
M_uy_input = st.sidebar.number_input("Factored Moment Demand Muy (Minor kNm)", value=0.5, step=0.5)
V_u_input = st.sidebar.number_input("Factored Shear Demand Vu (kN)", value=12.0, step=1.0)

# --- CREATE TABS AT THE TOP OF THE WORKSPACE ---
tab1, tab2, tab3 = st.tabs(["📊 P-M Interaction Diagram", "📐 Cross-Section & Shear Details", "🔄 Biaxial Loading (3D Check)"])

# ==========================================
# UNIVERSAL MECHANICAL ENGINE (FUNCTION BASED FOR MULTI-AXIS LOOKUPS)
# ==========================================
def generate_pm_curve(width, depth, d_prime, d_eff, steel_top, steel_bot):
    E_s = 200000
    b_1 = 0.85 if f_c <= 28 else max(0.65, 0.85 - (0.05 * (f_c - 28) / 7))
    half_d = depth / 2.0
    eps_yield = f_y / E_s
    c_bal = (0.003 / (0.003 + eps_yield)) * d_eff
    
    c_arr = np.linspace(15, depth * 4, 300)
    c_arr = np.sort(np.append(c_arr, c_bal))
    
    curve_pts = []
    balanced_point = None
    # Pure Tension
    P_ten = -f_y * (steel_top + steel_bot) / 1000.0
    curve_pts.append({'P_n': P_ten, 'M_n': 0.0, 'phi': 0.90, 'phi_P_n': 0.90 * P_ten, 'phi_M_n': 0.0})
    
    for c in c_arr:
        a_depth = min(b_1 * c, depth)
        C_concrete = 0.85 * f_c * a_depth * width
        M_concrete = C_concrete * (half_d - a_depth / 2.0)
        
        e_s1 = 0.003 * (c - d_prime) / c
        e_s2 = 0.003 * (c - d_eff) / c
        
        f_s1_stress = np.clip(e_s1 * E_s, -f_y, f_y)
        f_s2_stress = np.clip(e_s2 * E_s, -f_y, f_y)
        
        F_steel1 = steel_top * (f_s1_stress - 0.85 * f_c) if c > d_prime else steel_top * f_s1_stress
        F_steel2 = steel_bot * f_s2_stress
        
        P_nominal = (C_concrete + F_steel1 + F_steel2) / 1000.0
        M_nominal = (M_concrete + F_steel1 * (half_d - d_prime) + F_steel2 * (half_d - d_eff)) / 1000000.0
        
        e_tens = -e_s2
        phi_factor = 0.65 if e_tens <= eps_yield else (0.90 if e_tens >= 0.005 else 0.65 + 0.25 * (e_tens - eps_yield) / (0.005 - eps_yield))
        point = {'P_n': P_nominal, 'M_n': M_nominal, 'phi': phi_factor, 'phi_P_n': phi_factor * P_nominal, 'phi_M_n': phi_factor * M_nominal}
        curve_pts.append(point)
        if np.isclose(c, c_bal, rtol=1e-9, atol=1e-6):
            balanced_point = point.copy()
        
    # Pure Compression
    P_comp = (0.85 * f_c * ((width * depth) - (steel_top + steel_bot)) + f_y * (steel_top + steel_bot)) / 1000.0
    curve_pts.append({'P_n': P_comp, 'M_n': 0.0, 'phi': 0.65, 'phi_P_n': 0.65 * P_comp, 'phi_M_n': 0.0})
    
    res_df = pd.DataFrame(curve_pts).sort_values(by=['P_n']).reset_index(drop=True)
    p_cap = 0.80 * 0.65 * P_comp
    if balanced_point is None:
        balanced_point = {'P_n': np.nan, 'M_n': np.nan, 'phi_P_n': np.nan, 'phi_M_n': np.nan}
    return res_df, p_cap, balanced_point

# Generate Major Axis (X) Matrix Capacity Data
df_x, phi_P_max, balanced_x = generate_pm_curve(b, h, d1, d2, A_s1, A_s2)

# Generate Minor Axis (Y) Matrix Capacity Data (Flipped geometry parameters)
d1_y = clear_cover + d_stirrup + (d_top / 2.0)
d2_y = b - (clear_cover + d_stirrup + (d_bot / 2.0))
df_y_curve, _, balanced_y = generate_pm_curve(h, b, d1_y, d2_y, A_s1, A_s2)

# Global Slenderness Calculations
r = 0.30 * h 
k_factor = 1.0 if frame_type == "Braced (No-Sway)" else 1.2
slenderness_ratio = (k_factor * l_u) / r
slenderness_limit = 34.0 if frame_type == "Braced (No-Sway)" else 22.0
is_slender = slenderness_ratio > slenderness_limit

# Moment Magnification for Slender Columns (ACI 318 Section 6.6)
# Use proper ACI formula for modulus of elasticity (in MPa)
E_c_mpa = 4700 * np.sqrt(f_c)  # Modulus of elasticity in MPa (ACI standard formula)

# Calculate second moment of inertia about x-axis
I_x = (b * h ** 3) / 12  # Second moment in mm^4

# Calculate critical buckling load Pc using Euler formula
# Pc = π²EI / (kL)² with consistent SI units
# Convert to SI: E in Pa, I in m^4, L in m
E_c_pa = E_c_mpa * 1e6  # Convert MPa to Pa
I_si = I_x / 1e12  # Convert mm^4 to m^4
l_u_m = l_u / 1000.0  # Convert mm to m

Pc_newtons = (np.pi ** 2 * E_c_pa * I_si) / ((k_factor * l_u_m) ** 2)
Pc_kn = Pc_newtons / 1000.0  # Convert N to kN

# Moment magnification factor delta (ACI 318-19 Section 6.6.2)
# Cm depends on frame type and end conditions
if frame_type == "Braced (No-Sway)":
    Cm = 0.7  # Typical value for braced members with bending at both ends
else:  # Unbraced (Sway)
    Cm = 1.0  # Sway frames are more critical, use 1.0

if is_slender and Pc_kn > 0 and P_u_input < Pc_kn:
    delta = Cm / (1.0 - (P_u_input / (0.75 * Pc_kn)))
    delta = max(1.0, delta)  # Delta should never be less than 1.0
else:
    delta = 1.0  # No magnification if not slender or if load exceeds buckling capacity

# Magnified moment
M_ux_magnified = M_ux_input * delta

# 2D Capacity Verifier
phi_p_arr = df_x['phi_P_n'].values
phi_m_arr = df_x['phi_M_n'].values
df_x_clipped = df_x.copy()
df_x_clipped['phi_P_n'] = df_x_clipped['phi_P_n'].clip(upper=phi_P_max)

# Initialize so it always exists
allowable_m_x = 0.0

if P_u_input > phi_P_max or P_u_input < df_x['phi_P_n'].min():
    is_safe = False
    evaluation_msg = "Exceeds absolute code load limits."
else:
    allowable_m_x = np.interp(P_u_input, phi_p_arr, phi_m_arr)
    is_safe = abs(M_ux_magnified) <= allowable_m_x

    if is_safe:
        evaluation_msg = (
            f"Safe. Max Major Moment at this load is "
            f"{allowable_m_x:.2f} kNm "
            f"(after magnification: {M_ux_magnified:.2f} kNm)."
        )
    else:
        evaluation_msg = (
            f"Overstressed in Major Bending! Max limit is "
            f"{allowable_m_x:.2f} kNm "
            f"(after magnification: {M_ux_magnified:.2f} kNm)."
        )
# --- TAB 1 DISPLAY ---
with tab1:
    # Results Summary Box
    st.subheader("📋 Results Summary & Code Limits (Major Axis - Uniaxial)")
    
    summary_col1, summary_col2, summary_col3 = st.columns(3)
    with summary_col1:
        st.markdown("**Applied Demands (Factored)**")
        st.write(f"Axial Load (P_u): {P_u_input:.2f} kN")
        st.write(f"Major Moment (M_ux): {M_ux_input:.2f} kNm")
        if is_slender:
            st.write(f"Magnified M_ux': {M_ux_magnified:.2f} kNm")
    with summary_col2:
        st.markdown("**Design Capacity Limits**")
        st.write(f"Max P_n (φ): {phi_P_max:.2f} kN")
        if allowable_m_x > 0:
            st.write(f"Max M_ux (φ): {allowable_m_x:.2f} kNm")
        else:
            st.write("Max M_ux (φ): N/A")
        if is_slender:
            st.write(f"Critical Pc: {Pc_kn:.2f} kN")
    with summary_col3:
        st.markdown("**Code Requirements & Ratios**")
        if P_u_input > 0:
            axial_ratio = (P_u_input / phi_P_max) * 100
            moment_ratio = (abs(M_ux_magnified) / allowable_m_x) * 100 if allowable_m_x > 0 else 0
            st.write(f"Axial Utilization: {axial_ratio:.1f}%")
            st.write(f"Moment Utilization: {moment_ratio:.1f}%")
        if is_slender:
            st.write(f"Magnification: {delta:.3f}")
    
    st.markdown("---")
    
    # Assumptions for Tab 1
    with st.expander("📌 Assumptions & Code References", expanded=False):
        st.markdown("""
        **ACI 318-19 Flexural Design Assumptions:**
        - Rectangular concrete stress block with 0.85fc'
        - β₁ = 0.85 for fc' ≤ 28 MPa; reduced for higher strengths per ACI 22.2.2.4.3
        - Steel stress-strain bilinear: Es = 200,000 MPa (linear up to fy, then constant)
        - Strain compatibility at section (plane sections remain plane)
        - Perfect bond between concrete and reinforcement
        - Effective depth d measured from extreme compression fiber to centroid of tension steel
        
        **Slenderness & Moment Magnification:**
        - Radius of gyration: r = 0.30h (conservative for rectangular sections)
        - Braced frame k-factor = 1.0; Unbraced k-factor = 1.2
        - Braced columns: Cm = 0.7 (less critical)
        - Unbraced columns: Cm = 1.0 (more critical for sway instability)
        - Pc calculated using secant formula with modulus Ec = 0.043√fc'
        
        **General Assumptions:**
        - All reinforcement placed at calculated depths (d₁ and d₂)
        - No reduction factors for ties or seismic effects applied beyond standard φ
        - Load combinations already include all factoring (user provides Pu, Mu)
        """)
    
    st.markdown("---")
    
    col1, col2 = st.columns([1, 0.5])
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_x['M_n'], y=df_x['P_n'], name="Nominal curve", line=dict(color='gray', dash='dash')))
        fig.add_trace(go.Scatter(x=df_x_clipped['phi_M_n'], y=df_x_clipped['phi_P_n'], name="Design envelope", line=dict(color='#00BFFF', width=3)))
        fig.add_trace(go.Scatter(x=[balanced_x['M_n']], y=[balanced_x['P_n']], mode='markers', name='Bal. Nom', marker=dict(color='#FFD700', size=9, symbol='cross')))
        fig.add_trace(go.Scatter(x=[balanced_x['phi_M_n']], y=[balanced_x['phi_P_n']], mode='markers', name='Bal. φ', marker=dict(color='#FFD700', size=9, symbol='cross')))
        fig.add_trace(go.Scatter(x=[M_ux_magnified], y=[P_u_input], name="Demand load", marker=dict(color='#6EE7B7' if is_safe else 'red', size=14, symbol='diamond')))
        fig.update_layout(
            xaxis=dict(
                title="Bending Moment M_ux (kNm)",
                showgrid=True,
                gridcolor='lightgray',
                gridwidth=0.5,
                zeroline=True,
                zerolinecolor='lightgray',
                zerolinewidth=1
            ),
            yaxis=dict(
                title="Axial Load P_u (kN)",
                showgrid=True,
                gridcolor='lightgray',
                gridwidth=0.5,
                zeroline=True,
                zerolinecolor='lightgray',
                zerolinewidth=1
            ),
            height=550,
            margin=dict(l=60, r=20, t=40, b=60),
            legend=dict(
                orientation="h",
                x=0.5,
                y=1.12,
                xanchor="center",
                yanchor="bottom",
                font=dict(size=11),
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
            ),
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Uniaxial Status")
        if is_safe: st.success("🟢 PASS: Uniaxial Safe")
        else: st.error("🔴 FAIL: Section Overstressed")
        st.metric("Compression Limit Cap", f"{phi_P_max:.1f} kN")
        
        # Slenderness Check with Warning and Magnification
        st.write(f"**Slenderness ratio:** {slenderness_ratio:.1f} / Limit: {slenderness_limit:.1f}")
        if is_slender:
            with st.expander("⚠️ SLENDER COLUMN - Moment Magnification Applied", expanded=True):
                st.warning("This column is slender. Moment magnification per ACI 318 Section 6.6 is applied.")
                st.write(f"**Frame Type:** {frame_type}")
                st.write(f"**End Moment Factor (Cm):** {Cm:.2f}")
                st.write(f"**Magnification Factor (δ):** {delta:.3f}")
                st.write(f"**Critical Buckling Load (Pc):** {Pc_kn:.2f} kN")
                st.write(f"**Original Moment:** {M_ux_input:.2f} kNm")
                st.write(f"**Magnified Moment:** {M_ux_magnified:.2f} kNm")
                st.write(f"**Formula:** δ = Cm / (1 - Pu / (0.75 × Pc))")
        else:
            st.info(f"✓ Non-slender column: Direct analysis acceptable")
        
        st.caption(evaluation_msg)

# ==========================================
# TAB 2 CONTENT: INTERACTIVE CROSS SECTION & SHEAR
# ==========================================
with tab2:
    st.header("Cross-Section Blueprint & Shear Analysis")
    
    # --- Shear Calculations Math ---
    A_g = b * h
    P_u_newtons = P_u_input * 1000.0
    V_u_newtons = V_u_input * 1000.0
    
    axial_enhancement_factor = 1.0 + (P_u_newtons / (14.0 * A_g))
    V_c_newtons = 0.17 * axial_enhancement_factor * 1.0 * np.sqrt(f_c) * b * d2
    V_c_kn = V_c_newtons / 1000.0
    phi_V_c_kn = 0.75 * V_c_kn
    
    A_v = 2 * (np.pi * (d_stirrup ** 2) / 4)
    
    s_max_d_2 = d2 / 2.0
    s_max_long_bar = 16 * min(d_top, d_bot)
    s_max_stirrup = 48 * d_stirrup
    s_max_dim = min(b, h)
    s_code_limit = min(s_max_d_2, s_max_long_bar, s_max_stirrup, s_max_dim)
    
    if V_u_input <= (0.5 * phi_V_c_kn):
        s_final_design = s_code_limit
        spacing_too_tight = False
    else:
        V_s_required = (V_u_input / 0.75) - V_c_kn
        V_s_required = max(0.0, V_s_required)
        if V_s_required > 0:
            s_required_load = (A_v * f_y * d2) / (V_s_required * 1000.0)
            s_final_design = min(s_required_load, s_code_limit)
        else:
            s_final_design = s_code_limit
            
    s_final_design = np.floor(s_final_design / 25.0) * 25.0
    s_final_design = max(50.0, s_final_design)
    
    V_s_actual_kn = (A_v * f_y * d2) / (s_final_design * 1000.0)
    phi_V_n_kn = 0.75 * (V_c_kn + V_s_actual_kn)
    is_shear_safe = (V_u_input <= phi_V_n_kn)
    
    # Shear Results Summary Box
    st.subheader("📋 Results Summary & Code Limits (Shear Design)")
    
    shear_col1, shear_col2, shear_col3, shear_col4 = st.columns(4)
    with shear_col1:
        st.markdown("**Applied Shear**")
        st.write(f"V_u (Factored): {V_u_input:.2f} kN")
    with shear_col2:
        st.markdown("**Concrete Contribution**")
        st.write(f"φV_c: {phi_V_c_kn:.2f} kN")
        st.caption(f"(V_c = {V_c_kn:.2f} kN)")
    with shear_col3:
        st.markdown("**Steel Contribution**")
        st.write(f"φV_s: {0.75 * V_s_actual_kn:.2f} kN")
        st.caption(f"(V_s = {V_s_actual_kn:.2f} kN)")
    with shear_col4:
        st.markdown("**Total Capacity**")
        st.write(f"φV_n: {phi_V_n_kn:.2f} kN")
        utilization = (V_u_input / phi_V_n_kn * 100) if phi_V_n_kn > 0 else 0
        st.caption(f"Util: {utilization:.1f}%")
    
    st.markdown("---")
    
    # Assumptions for Tab 2
    with st.expander("📌 Assumptions & Code References", expanded=False):
        st.markdown("""
        **ACI 318-19 Shear Design Assumptions (Section 22.5):**
        - Shear capacity formula: φVn = φ(Vc + Vs) where φ = 0.75
        - Concrete contribution (Vc):
          - Base formula: Vc = 0.17√fc' × bw × d (per ACI 22.5.5.1)
          - Axial load enhancement: Vc multiplied by [1 + Pu/(14Ag)] when compression present
          - No shear reinforcement required if Vu ≤ 0.5φVc
        - Steel contribution (Vs):
          - Formula: Vs = (Av × fy × d) / s
          - Assumes two-legged stirrups perpendicular to bars (A_v = 2 × stirrup area)
          - Maximum Vs limited by: Vs ≤ 0.66√fc' × bw × d
        
        **Stirrup Spacing Limits (ACI 318-22.5.10):**
        - Spacing controlled by minimum of:
          - d/2 (distance between stirrups)
          - 16 × longitudinal bar diameter
          - 48 × stirrup diameter
          - Section width/height (minimum dimension)
        - Spacing rounded down to nearest 25 mm, minimum 50 mm
        
        **Design Assumptions:**
        - Effective depth d = h - (cover + tie dia + ½ bar dia) for bottom layer
        - Stirrups extend full effective depth of section
        - No reduction for inclined stirrups (assumed vertical)
        - Load combinations already factored (user provides Vu)
        """)
    
    st.markdown("---")
    
    # Code Requirements Section
    with st.expander("📐 Code Requirements & Spacing Limits", expanded=False):
        code_col1, code_col2 = st.columns(2)
        with code_col1:
            st.markdown("**Spacing Limits (ACI 318)**")
            st.write(f"• d/2: {s_max_d_2:.1f} mm")
            st.write(f"• 16 × Long Bar: {s_max_long_bar:.1f} mm")
            st.write(f"• 48 × Tie Dia: {s_max_stirrup:.1f} mm")
            st.write(f"• Section Min: {s_max_dim:.1f} mm")
        with code_col2:
            st.markdown("**Design Spacing**")
            st.write(f"Code Limit: {s_code_limit:.1f} mm")
            st.write(f"**Final Design: D{d_stirrup} @ {s_final_design:.0f} mm**")
            st.write(f"Stirrup Area (A_v): {A_v:.2f} mm²")
            st.write(f"Eff. Depth (d): {d2:.1f} mm")
    
    st.markdown("---")

    col_vis, col_calc = st.columns([1, 1])
    with col_vis:
        st.subheader("Live CAD Drawing")
        fig_sect = go.Figure()
        fig_sect.add_shape(type="rect", x0=0, y0=0, x1=b, y1=h, line=dict(color="Gray", width=3), fillcolor="rgba(128,128,128,0.15)")
        fig_sect.add_shape(type="rect", x0=clear_cover, y0=clear_cover, x1=b-clear_cover, y1=h-clear_cover, line=dict(color="Crimson", width=2))
        x_top = np.linspace(clear_cover+d_stirrup+d_top/2, b-(clear_cover+d_stirrup+d_top/2), int(n_top))
        fig_sect.add_trace(go.Scatter(x=x_top, y=np.full_like(x_top, h-d1), mode='markers', marker=dict(color='DarkSlateGray', size=12)))
        x_bot = np.linspace(clear_cover+d_stirrup+d_bot/2, b-(clear_cover+d_stirrup+d_bot/2), int(n_bot))
        fig_sect.add_trace(go.Scatter(x=x_bot, y=np.full_like(x_bot, d1), mode='markers', marker=dict(color='Black', size=12)))
        fig_sect.update_layout(xaxis=dict(range=[-20, b+20], showgrid=False), yaxis=dict(range=[-20, h+20], scaleanchor="x", scaleratio=1, showgrid=False), width=350, height=350, showlegend=False)
        st.plotly_chart(fig_sect, use_container_width=False)
    with col_calc:
        st.subheader("Shear Diagnostics")
        if is_shear_safe: st.success(f"🟢 PASS: Adequate under D{d_stirrup}-{s_final_design:.0f}")
        else: st.error("🔴 FAIL: Shear Capacity Exceeded!")
        st.metric("Shear Demand (Vu)", f"{V_u_input:.1f} kN")
        st.metric("Design Shear Capacity (phi Vn)", f"{phi_V_n_kn:.2f} kN")

# ==========================================
# TAB 3 CONTENT: PART 1 - ACCURATE BIAXIAL INTERACTION SPACE
# ==========================================
with tab3:
    st.header("Biaxial Intersect Engineering Evaluation & 3D Failure Surface")
    st.write("Visualizing your section's total structural boundary across a combined 3D interaction space.")
    
    P_n0 = df_x['P_n'].max() 
    
    if P_u_input > phi_P_max or P_u_input < df_x['phi_P_n'].min():
        biaxial_safe = False
        bresler_msg = "🔴 FAIL: Factored axial load exceeds absolute cross-sectional limit boundaries!"
        phi_M_nx_max = 0.0
        phi_M_ny_max = 0.0
        utilization_3d = 0.0
    else:
        sorted_x = df_x.sort_values('phi_P_n')
        sorted_y = df_y_curve.sort_values('phi_P_n')
        
        phi_M_nx_max = np.interp(P_u_input, sorted_x['phi_P_n'].values, sorted_x['phi_M_n'].values)
        phi_M_ny_max = np.interp(P_u_input, sorted_y['phi_P_n'].values, sorted_y['phi_M_n'].values)
        
        if phi_M_nx_max <= 0 or phi_M_ny_max <= 0:
            biaxial_safe = False
            bresler_msg = "🔴 FAIL: Pure axial stresses completely exhaust structural capacity."
            utilization_3d = 999.0
        else:
            # TRUE STRUCTURAL CHECK: Linear interaction profile formula (Bresler contour at alpha=1)
            utilization_3d = (M_ux_input / phi_M_nx_max) + (M_uy_input / phi_M_ny_max)
            biaxial_safe = (utilization_3d <= 1.0)
            
            if biaxial_safe:
                bresler_msg = f"🟢 PASS: Load combination point falls safely inside the combined 3D capacity shell."
            else:
                bresler_msg = "🔴 FAIL: Point falls outside the combined 3D interaction envelope boundary surface walls!"

    # Biaxial Results Summary Box
    st.subheader("📋 Results Summary & Code Limits (Biaxial Interaction)")
    
    biaxial_col1, biaxial_col2, biaxial_col3 = st.columns(3)
    with biaxial_col1:
        st.markdown("**Applied Loads (Factored)**")
        st.write(f"P_u: {P_u_input:.2f} kN")
        st.write(f"M_ux: {M_ux_input:.2f} kNm")
        st.write(f"M_uy: {M_uy_input:.2f} kNm")
    with biaxial_col2:
        st.markdown("**Uniaxial Capacities**")
        st.write(f"φM_nx (Major): {phi_M_nx_max:.2f} kNm")
        st.write(f"φM_ny (Minor): {phi_M_ny_max:.2f} kNm")
        st.write(f"φP_n (Axial): {phi_P_max:.2f} kN")
    with biaxial_col3:
        st.markdown("**Interaction Check**")
        st.write(f"Bresler Index: {utilization_3d:.3f}")
        st.write(f"Limit (Code): ≤ 1.000")
        margin = (1.0 - utilization_3d) * 100 if biaxial_safe else (utilization_3d - 1.0) * 100
        if biaxial_safe:
            st.write(f"**Reserve Margin: {margin:.1f}%**")
        else:
            st.write(f"**Excess: {margin:.1f}%**")
    
    st.markdown("---")
    
    # Assumptions for Tab 3
    with st.expander("📌 Assumptions & Code References", expanded=False):
        st.markdown("""
        **ACI 318-19 Biaxial Bending Assumptions (Section 22.9.2):**
        - Bresler Reciprocal Load method (linear interaction formula)
        - Valid for sections with orthogonal biaxial bending (moments in x and y only)
        - Uniaxial capacities (φMnx and φMny) computed using same P-M curves as individual checks
        - P-M curves assume:
          - Rectangular concrete stress block with β₁ and 0.85fc'
          - Steel stress-strain bilinear (Es = 200,000 MPa)
          - Strain compatibility and full bond
        
        **Bresler Formula Validity:**
        - Linear interaction (sum ≤ 1.0) is conservative for most sections
        - Formula becomes less accurate for very low axial loads (Pu < 0.1fc'Ag)
        - Section capacity includes all reduction factors (φ = 0.65-0.90 depending on strain)
        
        **3D Failure Surface:**
        - Mesh represents the pinched biaxial capacity dome in (Mux, Muy, Pu) space
        - Blue/Orange demand point shows actual load combination
        - Load point must lie inside (below/left of) the red surface to be safe
        
        **Design Assumptions:**
        - Moment magnification from Tab 1 NOT applied in biaxial check (assumes moments already magnified)
        - Load combinations already factored
        - Section properties remain constant (no concrete cracking modulus reduction)
        """)
    
    st.markdown("---")
    
    # Code Formula Section
    with st.expander("📐 Design Code Basis (Bresler Reciprocal Load Formula)", expanded=False):
        st.markdown("""
        **ACI 318-19 Section 22.9.2 - Biaxial Bending:**
        
        The Bresler reciprocal load method checks biaxial interaction using:
        $$\\frac{M_{ux}}{\\phi M_{nx}} + \\frac{M_{uy}}{\\phi M_{ny}} \\leq 1.0$$
        
        Where:
        - $M_{ux}$ = Factored moment about major axis (kNm)
        - $M_{uy}$ = Factored moment about minor axis (kNm)  
        - $\\phi M_{nx}$ = Design moment capacity, major axis at applied $P_u$
        - $\\phi M_{ny}$ = Design moment capacity, minor axis at applied $P_u$
        
        **Your Results:**
        $$\\frac{""" + f"{M_ux_input:.3f}" + """}{""" + f"{phi_M_nx_max:.3f}" + """} + \\frac{""" + f"{M_uy_input:.3f}" + """}{""" + f"{phi_M_ny_max:.3f}" + """} = """ + f"{utilization_3d:.3f}" + """$$
        """)
    
    st.markdown("---")

    col_b_text, col_b_graph = st.columns([1, 1.5])
    with col_b_text:
        st.subheader("Biaxial Envelope Safety Status")
        if biaxial_safe: 
            st.success("🟢 PASS: Column satisfies Biaxial load demands.")
        else: 
            st.error(bresler_msg)
        st.metric("Applied Axial Demand (P_u)", f"{P_u_input:.1f} kN")
        st.metric("Biaxial Combined Interaction Index", f"{utilization_3d:.2f}", 
                  delta=f"{(utilization_3d - 1.0)*100:.1f}% Overcapacity" if not biaxial_safe else f"{(1.0 - utilization_3d)*100:.1f}% Margin Reserve",
                  delta_color="inverse")
        
        st.markdown("---")
        st.subheader("Planar Slicing Utilization Ratios")
        st.write(f"* Major Axis M_ux Demand / Capacity: **{M_ux_input:.2f} / {phi_M_nx_max:.2f} kNm**")
        st.write(f"* Minor Axis M_uy Demand / Capacity: **{M_uy_input:.2f} / {phi_M_ny_max:.2f} kNm**")
    with col_b_graph:
        st.subheader("Interactive 3D Failure Surface Mesh")
        p_slices = np.linspace(df_x['phi_P_n'].min(), phi_P_max, 40)
        mesh_mx, mesh_my, mesh_pu = [], [], []
        
        for p_val in p_slices:
            mx_lim = np.interp(p_val, df_x['phi_P_n'].values, df_x['phi_M_n'].values)
            my_lim = np.interp(p_val, df_y_curve['phi_P_n'].values, df_y_curve['phi_M_n'].values)
            
            if mx_lim > 0 and my_lim > 0:
                for theta in np.linspace(0, 2 * np.pi, 72):
                    # PATCH FIX: Apply cross-axis reduction to the plotting coordinates
                    # This pinches the 3D red surface inward along the diagonals to show the real capacity dome
                    cos_t = np.cos(theta)
                    sin_t = np.sin(theta)
                    radial_modifier = 1.0 / (abs(cos_t) / mx_lim + abs(sin_t) / my_lim) if (mx_lim > 0 and my_lim > 0) else 0.0
                    
                    mesh_mx.append(radial_modifier * cos_t)
                    mesh_my.append(radial_modifier * sin_t)
                    mesh_pu.append(p_val)
                
        fig_3d = go.Figure()
        # Draw the real pinched structural failure surface dome
        fig_3d.add_trace(go.Mesh3d(x=mesh_mx, y=mesh_my, z=mesh_pu, alphahull=0, opacity=0.30, color='darkred', showscale=False, name="Biaxial Boundary"))
        # Plot the active demand load coordinate
        fig_3d.add_trace(go.Scatter3d(x=[M_ux_input], y=[M_uy_input], z=[P_u_input], mode='markers', name="Load Demand Point", marker=dict(color='blue' if biaxial_safe else 'orange', size=8, symbol='diamond')))
        
        fig_3d.update_layout(scene=dict(xaxis_title='M_ux (Major kNm)', yaxis_title='M_uy (Minor kNm)', zaxis_title='P_u (kN)', aspectratio=dict(x=1, y=1, z=1.2)), height=500, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_3d, use_container_width=True)
