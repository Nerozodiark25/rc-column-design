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
        
        curve_pts.append({'P_n': P_nominal, 'M_n': M_nominal, 'phi': phi_factor, 'phi_P_n': phi_factor * P_nominal, 'phi_M_n': phi_factor * M_nominal})
        
    # Pure Compression
    P_comp = (0.85 * f_c * ((width * depth) - (steel_top + steel_bot)) + f_y * (steel_top + steel_bot)) / 1000.0
    curve_pts.append({'P_n': P_comp, 'M_n': 0.0, 'phi': 0.65, 'phi_P_n': 0.65 * P_comp, 'phi_M_n': 0.0})
    
    res_df = pd.DataFrame(curve_pts).sort_values(by=['P_n']).reset_index(drop=True)
    p_cap = 0.80 * 0.65 * P_comp
    return res_df, p_cap

# Generate Major Axis (X) Matrix Capacity Data
df_x, phi_P_max = generate_pm_curve(b, h, d1, d2, A_s1, A_s2)

# Generate Minor Axis (Y) Matrix Capacity Data (Flipped geometry parameters)
d1_y = clear_cover + d_stirrup + (d_top / 2.0)
d2_y = b - (clear_cover + d_stirrup + (d_bot / 2.0))
df_y_curve, _ = generate_pm_curve(h, b, d1_y, d2_y, A_s1, A_s2)

# Global Slenderness Calculations
r = 0.30 * h 
k_factor = 1.0 if frame_type == "Braced (No-Sway)" else 1.2
slenderness_ratio = (k_factor * l_u) / r
slenderness_limit = 34.0 if frame_type == "Braced (No-Sway)" else 22.0
is_slender = slenderness_ratio > slenderness_limit

# 2D Capacity Verifier
phi_p_arr = df_x['phi_P_n'].values
phi_m_arr = df_x['phi_M_n'].values
df_x_clipped = df_x.copy()
df_x_clipped['phi_P_n'] = df_x_clipped['phi_P_n'].clip(upper=phi_P_max)

if P_u_input > phi_P_max or P_u_input < df_x['phi_P_n'].min():
    is_safe, evaluation_msg = False, "Exceeds absolute code load limits."
else:
    allowable_m_x = np.interp(P_u_input, phi_p_arr, phi_m_arr)
    is_safe = abs(M_ux_input) <= allowable_m_x
    evaluation_msg = f"Safe. Max Major Moment at this load is {allowable_m_x:.2f} kNm." if is_safe else f"Overstressed in Major Bending! Max limit is {allowable_m_x:.2f} kNm."

# --- TAB 1 DISPLAY ---
with tab1:
    col1, col2 = st.columns([3, 1])
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_x['M_n'], y=df_x['P_n'], name="Nominal Curve (Pn-Mn)", line=dict(color='lightgray', dash='dash')))
        fig.add_trace(go.Scatter(x=df_x_clipped['phi_M_n'], y=df_x_clipped['phi_P_n'], name="Design Envelope (phi)", line=dict(color='darkred', width=3)))
        fig.add_trace(go.Scatter(x=[M_ux_input], y=[P_u_input], name="Load Demand", marker=dict(color='blue' if is_safe else 'orange', size=14, symbol='diamond')))
        fig.update_layout(xaxis_title="Bending Moment M_ux (kNm)", yaxis_title="Axial Load P_u (kN)", height=550)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Uniaxial Status")
        if is_safe: st.success("🟢 PASS: Uniaxial Safe")
        else: st.error("🔴 FAIL: Section Overstressed")
        st.metric("Compression Limit Cap", f"{phi_P_max:.1f} kN")
        st.write(f"**Slenderness ratio:** {slenderness_ratio:.1f} / Limit: {slenderness_limit:.1f}")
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
        
        # --- ENFORCE CONSTRUCTIBLE GAP PROTECTION ---
        min_clear_allowed = (4.0 / 3.0) * 20.0
        min_center_spacing = min_clear_allowed + d_stirrup
        
        if s_final_design < min_center_spacing:
            spacing_too_tight = True
            s_final_design = 50.0  
        else:
            spacing_too_tight = False
            s_final_design = max(50.0, s_final_design)
            
    V_s_actual_kn = (A_v * f_y * d2) / (s_final_design * 1000.0)
    phi_V_s_kn = 0.75 * V_s_actual_kn
    phi_V_n_kn = 0.75 * (V_c_kn + V_s_actual_kn)
    is_shear_safe = (V_u_input <= phi_V_n_kn) and (not spacing_too_tight)

    # --- Split View Layout ---
    col_vis, col_calc = st.columns([1, 1])
    
    with col_vis:
        st.subheader("Live CAD Cross-Section Drawing")
        fig_sect = go.Figure()
        
        fig_sect.add_shape(type="rect", x0=0, y0=0, x1=b, y1=h, line=dict(color="Gray", width=3), fillcolor="rgba(128,128,128,0.15)")
        fig_sect.add_shape(type="rect", x0=clear_cover, y0=clear_cover, x1=b-clear_cover, y1=h-clear_cover, line=dict(color="Crimson", width=2))
        
        if n_top > 1:
            x_top = np.linspace(clear_cover + d_stirrup + d_top/2, b - (clear_cover + d_stirrup + d_top/2), int(n_top))
            y_top = np.full_like(x_top, h - d1)
            fig_sect.add_trace(go.Scatter(x=x_top, y=y_top, mode='markers', name=f"Top: {int(n_top)}×D{d_top}", marker=dict(color='DarkSlateGray', size=d_top*1.2, symbol='circle')))
        if n_bot > 1:
            x_bot = np.linspace(clear_cover + d_stirrup + d_bot/2, b - (clear_cover + d_stirrup + d_bot/2), int(n_bot))
            y_bot = np.full_like(x_bot, d1)
            fig_sect.add_trace(go.Scatter(x=x_bot, y=y_bot, mode='markers', name=f"Bottom: {int(n_bot)}×D{d_bot}", marker=dict(color='Black', size=d_bot*1.2, symbol='circle')))

        fig_sect.update_layout(
            xaxis=dict(range=[-20, b+20], constrain="domain", showgrid=False, zeroline=False),
            yaxis=dict(range=[-20, h+20], scaleanchor="x", scaleratio=1, showgrid=False, zeroline=False),
            width=400, height=400, showlegend=True, margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_sect, use_container_width=False)
        st.caption(f"📐 Geometry: d'={d1:.1f} mm | d={d2:.1f} mm | Effective shear width b={b} mm")

    with col_calc:
        st.subheader("Shear Diagnostics & Code Rules")
        if spacing_too_tight:
            st.error("🔴 CRITICAL COUPLING FAILURE: Required stirrup spacing is too dense for aggregate pouring! Increase dimensions (b or h).")
        elif is_shear_safe:
            st.success(f"🟢 PASS: Total Shear Capacity is ADEQUATE under D{d_stirrup}-{s_final_design:.0f}")
        else:
            st.error("🔴 FAIL: Total Shear Capacity is INADEQUATE! Decrease link spacing or scale up dimensions.")
            
        st.metric("Factored Shear Demand (Vu)", f"{V_u_input:.1f} kN")
        st.metric("TOTAL DESIGN CAPACITY (phi Vn)", f"{phi_V_n_kn:.2f} kN")
        
        if spacing_too_tight:
            st.warning("⚠️ Execution Blocked: Cannot recommend an unconstructible layout.")
        else:
            st.info(f"💡 **Recommended Detailing Layout:** Install **D{d_stirrup}** stirrups spaced at **{s_final_design:.0f} mm** centers (e.g., **D{d_stirrup}-{s_final_design:.0f}**).")
        
        st.markdown("---")
        st.markdown("### Step-by-Step Shear Math Run")
        st.write(f"**1. Gross Structural Area (\(A_g\)):** {A_g:,} mm²")
        st.write(f"**2. Compression Enhancer:** {axial_enhancement_factor:.4f}")
        st.write(f"**3. Concrete Strength (\(\\phi V_c\)):** {phi_V_c_kn:.2f} kN")
        st.write(f"**4. Stirrup Strength (\(\\phi V_s\)):** {phi_V_s_kn:.2f} kN")
        st.write(f"**5. Combined Resistance (\(\\phi V_n\)):** {phi_V_n_kn:.2f} kN")
        
        st.markdown("---")
        st.markdown("### Max Code Spacing Caps")
        st.write(f"* Based on Depth (\(d/2\)): **{s_max_d_2:.1f} mm**")
        st.write(f"* Based on Main Bar: **{s_max_long_bar:.1f} mm**")
        st.write(f"* Based on Stirrup: **{s_max_stirrup:.1f} mm**")
        st.write(f"* Based on Min Dimension: **{s_max_dim:.1f} mm**")
        st.markdown(f"**Governing Code Cap:** `{s_code_limit:.1f} mm`")

# ==========================================
# TAB 3 CONTENT: BIAXIAL LOADING ANALYSIS WITH 3D INTERACTION DIAGRAM
# ==========================================
with tab3:
    st.header("Biaxial Intersect Engineering Evaluation & 3D Failure Surface")
    st.write("Visualizing your section's total structural boundary across a combined 3D interaction space.")
    
    # 1. Obtain strict pure concentric nominal squash load (P_n0)
    P_n0 = df_x['P_n'].max() 
    phi_P_n0 = 0.65 * P_n0
    
    # 2. Extract Uni-axial Moment limits matching current user P_u demand layer
    phi_P_array = df_x['phi_P_n'].values
    M_nx_allowable = np.interp(P_u_input, phi_P_array, df_x['M_n'].values)
    M_ny_allowable = np.interp(P_u_input, df_y_curve['phi_P_n'].values, df_y_curve['M_n'].values)
    
    # 3. Inverse lookup of nominal P_nx capacity based on user M_ux demand
    P_nx_nominal = np.interp(M_ux_input / 0.65, df_x['M_n'].values, df_x['P_n'].values)
    P_ny_nominal = np.interp(M_uy_input / 0.65, df_y_curve['M_n'].values, df_y_curve['P_n'].values)
    
    # 4. Core Execution of Bresler's Reciprocal Equation Formula
    if P_nx_nominal <= 0 or P_ny_nominal <= 0:
        biaxial_safe = False
        bresler_msg = "Demand actions scale completely out of safe structural coordinate bounds."
        phi_P_nb_combined = 0.0
    else:
        inv_P_nb = (1.0 / P_nx_nominal) + (1.0 / P_ny_nominal) - (1.0 / P_n0)
        P_nb_combined = 1.0 / inv_P_nb
        phi_P_nb_combined = min(0.65 * P_nb_combined, phi_P_max)
        biaxial_safe = P_u_input <= phi_P_nb_combined
        bresler_msg = f"Combined Biaxial Capacity at this eccentricity path is {phi_P_nb_combined:.2f} kN."
        
    # --- Split View: Diagnostics on Left, 3D Graph on Right ---
    col_b_text, col_b_graph = st.columns([1, 2])
    
    with col_b_text:
        st.subheader("Bresler Reciprocal Check")
        if biaxial_safe:
            st.success("🟢 PASS: Column satisfies Biaxial load demands.")
        else:
            st.error("🔴 FAIL: Section Overstressed under combined biaxial actions!")
            
        st.metric("Applied Load Demand (P_u)", f"{P_u_input:.1f} kN")
        st.metric("Biaxial Combined Capacity (phi Pn)", f"{phi_P_nb_combined:.2f} kN")
        st.caption(f"Analysis Verdict: {bresler_msg}")
        
        st.markdown("---")
        st.subheader("Biaxial Utilization Ratios")
        phi_M_nx = 0.65 * M_nx_allowable
        phi_M_ny = 0.65 * M_ny_allowable
        
        ratio_x = M_ux_input / phi_M_nx if phi_M_nx > 0 else 0
        ratio_y = M_uy_input / phi_M_ny if phi_M_ny > 0 else 0
        combined_contour_index = ratio_x + ratio_y
        
        st.write(f"* Major Axis M_ux Demand / Capacity: {M_ux_input:.2f} / {phi_M_nx:.2f} kNm")
        st.write(f"* Minor Axis M_uy Demand / Capacity: {M_uy_input:.2f} / {phi_M_ny:.2f} kNm")
        
        if combined_contour_index <= 1.0:
            st.info(f"📈 Combined Contour Index is **{combined_contour_index:.2f} ≤ 1.0** (Satisfied).")
        else:
            st.warning(f"📉 Combined Contour Index is **{combined_contour_index:.2f} > 1.0** (Overstressed).")

    with col_b_graph:
        st.subheader("Interactive 3D Failure Surface Mesh")
        
        # --- Generate 3D Mathematical Surface Shell Mesh Points ---
        # We sample slices of the axial load range, and generate elliptical moment profiles for each layer
        p_slices = np.linspace(df_x['phi_P_n'].min(), phi_P_max, 40)
        
        mesh_mx = []
        mesh_my = []
        mesh_pu = []
        
        for p_val in p_slices:
            # Look up pure uniaxial limits at this specific axial height
            mx_lim = np.interp(p_val, df_x['phi_P_n'].values, df_x['phi_M_n'].values)
            my_lim = np.interp(p_val, df_y_curve['phi_P_n'].values, df_y_curve['phi_M_n'].values)
            
            # Form an elliptical ring contour slice mapping 360 angular sectors
            angles = np.linspace(0, 2 * np.pi, 36)
            for theta in angles:
                mesh_mx.append(mx_lim * np.cos(theta))
                mesh_my.append(my_lim * np.sin(theta))
                mesh_pu.append(p_val)
                
        # --- Build 3D Plotly Figure ---
        fig_3d = go.Figure()
        
        # Plot the semi-transparent 3D envelope structure skin
        fig_3d.add_trace(go.Mesh3d(
            x=mesh_mx, y=mesh_my, z=mesh_pu,
            alphahull=0,
            opacity=0.25,
            color='darkred',
            name='3D Design Envelope (phi Pn)',
            showscale=False
        ))
        
        # Plot the active floating demand target point coordinate
        fig_3d.add_trace(go.Scatter3d(
            x=[M_ux_input], y=[M_uy_input], z=[P_u_input],
            mode='markers',
            name='Applied Loading (Mux, Muy, Pu)',
            marker=dict(color='blue' if biaxial_safe else 'orange', size=8, symbol='diamond')
        ))
        
        # Configure advanced 3D orbital boundaries look layout scene
        fig_3d.update_layout(
            scene=dict(
                xaxis_title='Moment M_ux (Major kNm)',
                yaxis_title='Moment M_uy (Minor kNm)',
                zaxis_title='Axial Load P_u (kN)',
                aspectmode='manual',
                aspectratio=dict(x=1, y=1, z=1.2)
            ),
            height=600,
            margin=dict(l=0, r=0, t=30, b=0),
            legend=dict(yanchor="top", y=0.95, xanchor="left", x=0.05)
        )
        st.plotly_chart(fig_3d, use_container_width=True)
