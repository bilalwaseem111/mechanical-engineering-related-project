# app.py
# Wind Turbine Performance Predictor
# Built for: Bilal Waseem — clean, no-sidebar, animated UI, light non-white theme
# Requirements: streamlit, numpy, pandas, plotly, scipy

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO
from scipy.special import gamma as gamma_fn

# -------------------- Page Setup --------------------
st.set_page_config(page_title="Wind Turbine Performance Predictor", layout="wide")

# -------------------- Custom Theming & Animations (No White Anywhere) --------------------
CUSTOM_CSS = """
<style>
/* Global pastel gradient background (not white) */
[data-testid="stAppViewContainer"] {
  background: linear-gradient(135deg, #E3F2FD, #E8F5E9 35%, #FFF3E0 85%);
}

/* Hide sidebar completely (even collapsed icon) */
[data-testid="stSidebar"], section[aria-label="main"] + div {
  display: none !important;
}

/* Main container + cards */
.block-container {
  padding-top: 1rem;
  padding-bottom: 2rem;
}

/* Bouncing, underlined animated heading */
.bounce-title {
  font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial;
  font-size: clamp(36px, 6vw, 64px);
  font-weight: 800;
  letter-spacing: 0.5px;
  text-align: center;
  color: #263238;
  position: relative;
  margin-top: 50px;
  line-height: 1.1;
  animation: bounce 2s infinite;
}
.bounce-title:after {
  content: "";
  position: absolute;
  left: 50%;
  transform: translateX(-50%);
  bottom: -8px;
  width: min(520px, 80%);
  height: 6px;
  background: linear-gradient(90deg, #80DEEA, #A5D6A7, #FFCC80);
  border-radius: 6px;
  animation: underline-sweep 3.2s ease-in-out infinite;
}
@keyframes bounce {
  0%, 20%, 50%, 80%, 100% { transform: translateY(0);}
  40% { transform: translateY(-6px);}
  60% { transform: translateY(-3px);}
}
@keyframes underline-sweep {
  0% {opacity: 0.75; width: 20%;}
  50% {opacity: 1; width: 80%;}
  100% {opacity: 0.85; width: 20%;}
}

/* Soft card style */
.soft-card {
  background: rgba(255,255,255,0.55);
  backdrop-filter: blur(6px);
  border: 1px solid rgba(38,50,56,0.08);
  border-radius: 18px;
  padding: 18px 16px;
  box-shadow: 0 8px 24px rgba(38,50,56,0.08);
}

/* Inputs container */
.inputs-card {
  background: rgba(227, 242, 253, 0.65);
  border: 1px solid rgba(2,136,209,0.12);
}

/* Animated buttons */
.stButton > button {
  background: linear-gradient(135deg, #80DEEA, #A5D6A7);
  color: #1b1f23;
  border: none;
  border-radius: 12px;
  padding: 0.65rem 1.1rem;
  font-weight: 700;
  transition: transform 0.15s ease, box-shadow 0.2s ease;
  box-shadow: 0 6px 16px rgba(2,136,209,0.25);
}
.stButton > button:hover {
  transform: translateY(-2px) scale(1.02);
  box-shadow: 0 10px 22px rgba(76,175,80,0.25);
}
.stButton > button:active {
  transform: translateY(0);
}

/* Plotly containers background (pastel) */
.plotly-container {
  background: rgba(248, 249, 250, 0.6);
  border-radius: 14px;
  padding: 10px;
  border: 1px solid rgba(38,50,56,0.08);
}

/* Footer */
.footer {
  margin-top: 28px;
  text-align: center;
  color: #37474F;
  font-size: 14px;
  padding: 12px;
  border-radius: 14px;
  background: rgba(224,242,241,0.7);
  border: 1px solid rgba(38,50,56,0.07);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown('<div class="bounce-title">Wind Turbine Performance Predictor</div>', unsafe_allow_html=True)

# -------------------- Utility Functions --------------------
def air_density_from_temp_alt(temp_c: float, altitude_m: float) -> float:
    """
    Approximate air density using ISA (simplified).
    temp_c: ambient temperature (°C)
    altitude_m: altitude above sea level (m)
    """
    T0 = 288.15       # K
    P0 = 101325.0     # Pa
    L = 0.0065        # K/m (lapse rate)
    R = 287.058       # J/(kg·K)
    g = 9.80665       # m/s^2
    T = (temp_c + 273.15)
    # Adjust sea-level temperature for altitude (ISA)
    T_alt = T0 - L * altitude_m
    if T_alt <= 0:
        T_alt = 1.0
    P_alt = P0 * (T_alt / T0) ** (g / (R * L))
    rho_alt = P_alt / (R * T)  # using actual ambient T at site
    return max(0.6, min(1.4, rho_alt))

def weibull_pdf(v, k, c):
    """Weibull PDF for wind speed v (m/s) with shape k and scale c."""
    v = np.array(v, dtype=float)
    pdf = (k / c) * (v / c) ** (k - 1) * np.exp(-(v / c) ** k)
    pdf[v < 0] = 0.0
    return pdf

def weibull_mean_speed(k, c):
    """Mean of Weibull distribution."""
    return c * gamma_fn(1.0 + 1.0 / k)

def cp_curve(lambda_vals, pitch_deg, cp_max=0.48, lambda_opt=7.0):
    """
    Generic Cp-TSR curve with pitch effect (reduction with pitch away from 0 deg).
    Clipped to Betz limit.
    """
    lam = np.maximum(1e-6, np.array(lambda_vals, dtype=float))
    base = (2 * lam / (lam + lambda_opt)) * np.exp(-lambda_opt / (lam + 1e-6))
    base = base / np.max(base) if np.max(base) > 0 else base
    pitch_factor = np.clip(np.cos(np.radians(pitch_deg)) ** 1.5, 0.0, 1.0)
    cp = np.clip(cp_max * base * pitch_factor, 0.0, 0.593)  # Betz limit cap
    return cp

def power_from_curve(v, R, rho, cp_opt, eta_drive=0.94):
    """Power from Betz-based equation: P = 0.5*rho*A*V^3*Cp*eta."""
    A = np.pi * R ** 2
    return 0.5 * rho * A * (v ** 3) * cp_opt * eta_drive

def apply_ratings(power_w, v, cut_in, rated_v, cut_out, rated_power_w):
    """Enforce cut-in, rated plateau, and cut-out on the raw aerodynamic power."""
    p = np.array(power_w, dtype=float)
    p[v < cut_in] = 0.0
    p[(v >= rated_v) & (v <= cut_out)] = rated_power_w
    p[v > cut_out] = 0.0
    p[(v >= cut_in) & (v < rated_v)] = np.minimum(p[(v >= cut_in) & (v < rated_v)], rated_power_w)
    return p

def wind_shear_adjust(v_ref, z_ref, z_hub, alpha):
    """Power-law wind shear: V(z) = V_ref * (z/z_ref)^alpha"""
    return v_ref * (z_hub / z_ref) ** alpha

def capacity_factor(aep_kwh, rated_kw):
    hours = 365 * 24
    return (aep_kwh / (rated_kw * hours)) if rated_kw > 0 else 0.0

def format_kw_mw(watts):
    if watts >= 1e6:
        return f"{watts/1e6:.2f} MW"
    return f"{watts/1e3:.1f} kW"

# -------------------- Input Panel (No Sidebar) --------------------
st.subheader("Configuration")

colA, colB, colC, colD = st.columns(4)
with colA:
    rotor_d = st.number_input("Rotor Diameter (m)", min_value=5.0, max_value=240.0, value=120.0, step=1.0)
    hub_h = st.number_input("Hub Height (m)", min_value=10.0, max_value=200.0, value=100.0, step=1.0)
    rated_power_kw = st.number_input("Rated Power (kW)", min_value=100.0, max_value=15000.0, value=5000.0, step=100.0)
    pitch_deg = st.slider("Pitch Angle (deg)", min_value=-2.0, max_value=10.0, value=0.0, step=0.5)
with colB:
    cut_in = st.number_input("Cut-in Speed (m/s)", min_value=1.0, max_value=6.0, value=3.0, step=0.1)
    rated_v = st.number_input("Rated Speed (m/s)", min_value=6.0, max_value=17.0, value=11.5, step=0.1)
    cut_out = st.number_input("Cut-out Speed (m/s)", min_value=15.0, max_value=30.0, value=25.0, step=0.5)
    drivetrain_eta = st.slider("Drivetrain Efficiency", min_value=0.80, max_value=0.99, value=0.94, step=0.01)
with colC:
    temp_c = st.number_input("Ambient Temperature (°C)", min_value=-20.0, max_value=50.0, value=15.0, step=0.5)
    altitude = st.number_input("Site Altitude (m)", min_value=0.0, max_value=3500.0, value=200.0, step=10.0)
    z_ref = st.number_input("Reference Height for Wind (m)", min_value=5.0, max_value=50.0, value=10.0, step=1.0)
    shear_alpha = st.slider("Wind Shear Exponent α", min_value=0.05, max_value=0.4, value=0.18, step=0.01)
with colD:
    k_weibull = st.slider("Weibull Shape k", min_value=1.2, max_value=3.5, value=2.0, step=0.1)
    c_weibull = st.slider("Weibull Scale c (m/s)", min_value=4.0, max_value=14.0, value=8.5, step=0.1)
    avail = st.slider("Turbine Availability", min_value=0.85, max_value=0.99, value=0.96, step=0.01)
    other_losses = st.slider("Other Losses (wake, electrical)", min_value=0.00, max_value=0.15, value=0.06, step=0.01)

st.markdown('</div>', unsafe_allow_html=True)

# -------------------- Optional Data Upload -------------------
st.subheader("Optional: Upload Measured Wind Speeds (CSV)")

up_col1, up_col2 = st.columns([2,1])
with up_col1:
    uploaded = st.file_uploader("Upload a CSV with a column named 'wind_speed' (m/s) at reference height.", type=["csv"])
with up_col2:
    st.caption("If you upload data, Weibull fitting is skipped and AEP is computed from your measurements.")

st.markdown('</div>', unsafe_allow_html=True)

# -------------------- Compute --------------------
R = rotor_d / 2.0
rho = air_density_from_temp_alt(temp_c, altitude)
rated_power_w = rated_power_kw * 1000.0

# Speed grid
v_grid = np.linspace(0.0, 35.0, 351)

# Adjust speed to hub height
v_hub_grid = wind_shear_adjust(v_grid, z_ref, hub_h, shear_alpha)

# Cp curve and operating point (variable-speed tracking: maintain near-opt TSR)
lambda_vals = np.linspace(2, 14, 400)
cp_vals = cp_curve(lambda_vals, pitch_deg=pitch_deg, cp_max=0.48, lambda_opt=7.0)
cp_opt = np.max(cp_vals)

# Raw aerodynamic power then apply ratings
raw_power = power_from_curve(v_hub_grid, R, rho, cp_opt, eta_drive=drivetrain_eta)
power_curve = apply_ratings(raw_power, v_hub_grid, cut_in, rated_v, cut_out, rated_power_w)

# Weibull or empirical PDF
if uploaded is not None:
    try:
        df_u = pd.read_csv(uploaded)
        speeds_ref = df_u["wind_speed"].astype(float).values
        speeds_hub = wind_shear_adjust(speeds_ref, z_ref, hub_h, shear_alpha)
        speeds_hub = speeds_hub[(speeds_hub >= 0) & (speeds_hub <= 40)]
        # Empirical pdf on grid
        hist, edges = np.histogram(speeds_hub, bins=50, range=(0, 35), density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        pdf_emp = np.interp(v_hub_grid, centers, hist, left=0, right=0)
        pdf = pdf_emp / (np.trapz(pdf_emp, v_hub_grid) + 1e-12)
        mean_wind = float(np.mean(speeds_hub)) if speeds_hub.size > 0 else weibull_mean_speed(k_weibull, c_weibull)
        source_mode = "Measured CSV"
    except Exception:
        pdf = weibull_pdf(v_hub_grid, k_weibull, c_weibull)
        mean_wind = weibull_mean_speed(k_weibull, c_weibull)
        source_mode = "Weibull (fallback due to CSV issue)"
else:
    pdf = weibull_pdf(v_hub_grid, k_weibull, c_weibull)
    mean_wind = weibull_mean_speed(k_weibull, c_weibull)
    source_mode = "Weibull"

# Normalize PDF
pdf = pdf / (np.trapz(pdf, v_hub_grid) + 1e-12)

# Expected power and AEP
expected_power = power_curve * pdf  # W * probability density at speed
aep_wh = np.trapz(power_curve * pdf, v_hub_grid) * 8760.0  # W * pdf integrated gives expected W; times hours
gross_aep_kwh = aep_wh / 1000.0
net_aep_kwh = gross_aep_kwh * avail * (1 - other_losses)

cap_factor = capacity_factor(net_aep_kwh, rated_power_kw)

# Simple LCOE sketch (optional KPI): user-level default assumptions
capex_usd_per_kw = 1300  # editable via expander
opex_pct = 0.025
lifetime_yrs = 20
discount_rate = 0.07

# -------------------- Actions Row --------------------
act1, act2, act3, act4 = st.columns([1,1,1,3])
with act1:
    recompute = st.button("Recalculate")
with act2:
    # The button is mostly decorative; recompute is live anyway.
    st.button("Animate UI")
with act3:
    st.button("Generate Report")

# -------------------- KPIs --------------------
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric("Air Density", f"{rho:.3f} kg/m³")
with k2:
    st.metric("Mean Wind Speed", f"{mean_wind:.2f} m/s")
with k3:
    st.metric("Rated Power", format_kw_mw(rated_power_w))
with k4:
    st.metric("Net AEP", f"{net_aep_kwh:,.0f} kWh/yr")

# -------------------- Advanced Options --------------------
with st.expander("Advanced Options & Loss/Cost Assumptions"):
    c1, c2, c3 = st.columns(3)
    with c1:
        capex_usd_per_kw = st.number_input("CAPEX (USD/kW)", 800, 3000, 1300, 50)
        opex_pct = st.number_input("OPEX (% of CAPEX/yr)", 0.5, 6.0, 2.5, 0.1) / 100.0
    with c2:
        lifetime_yrs = st.number_input("Project Lifetime (years)", 10, 30, 20, 1)
        discount_rate = st.number_input("Discount Rate (%)", 3.0, 12.0, 7.0, 0.5) / 100.0
    with c3:
        st.write("Operating Notes:")
        st.markdown("- Availability applied to AEP\n- Other losses include wake, icing, electrical")
    # Simplified LCOE (very coarse, for display only)
    rated_kw = rated_power_kw
    capex_total = capex_usd_per_kw * rated_kw
    # CRF (capital recovery factor)
    if discount_rate > 0:
        crf = (discount_rate * (1 + discount_rate) ** lifetime_yrs) / ((1 + discount_rate) ** lifetime_yrs - 1)
    else:
        crf = 1.0 / lifetime_yrs
    annualized_capex = capex_total * crf
    annual_opex = capex_total * opex_pct
    lcoe = (annualized_capex + annual_opex) / max(net_aep_kwh, 1.0)  # USD/kWh
    st.markdown(f"**Estimated LCOE:** ${lcoe:.3f} per kWh (illustrative)")

# -------------------- Data for Plots --------------------
df_power = pd.DataFrame({
    "Wind Speed @ Hub (m/s)": v_hub_grid,
    "Power (kW)": power_curve / 1000.0,
    "PDF": pdf
})
df_cp = pd.DataFrame({
    "TSR (λ)": lambda_vals,
    "Cp": cp_vals
})

# Cumulative AEP vs Speed
cumulative_aep = np.cumsum(power_curve * pdf) / np.sum(power_curve * pdf + 1e-12)
df_aep = pd.DataFrame({
    "Wind Speed @ Hub (m/s)": v_hub_grid,
    "Cumulative Share of Expected Power": cumulative_aep
})

# -------------------- Plots (Up to Four) --------------------
def pastel_plotly_layout(fig, title):
    fig.update_layout(
        title=title,
        title_x=0.02,
        paper_bgcolor="rgba(236, 239, 241, 0.7)",  # light blue-grey, non-white
        plot_bgcolor="rgba(232, 245, 233, 0.4)",   # light green tint
        margin=dict(l=40, r=20, t=60, b=40),
        font=dict(color="#263238"),
        hovermode="x unified",
        legend=dict(bgcolor="rgba(255,255,255,0.3)", bordercolor="rgba(0,0,0,0.05)")
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(0,0,0,0.08)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.08)")
    return fig

g1, g2 = st.columns(2)
with g1:
    fig_power = go.Figure()
    fig_power.add_trace(go.Scatter(x=df_power["Wind Speed @ Hub (m/s)"], y=df_power["Power (kW)"],
                                   mode="lines", name="Power Curve"))
    fig_power = pastel_plotly_layout(fig_power, "Power Curve vs Wind Speed")
    st.plotly_chart(fig_power, use_container_width=True)

with g2:
    fig_pdf = go.Figure()
    fig_pdf.add_trace(go.Scatter(x=df_power["Wind Speed @ Hub (m/s)"], y=df_power["PDF"],
                                 mode="lines", name=f"{source_mode} PDF"))
    fig_pdf = pastel_plotly_layout(fig_pdf, "Wind Speed Distribution (PDF)")
    st.plotly_chart(fig_pdf, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

g3, g4 = st.columns(2)
with g3:
    fig_aep = go.Figure()
    fig_aep.add_trace(go.Scatter(x=df_aep["Wind Speed @ Hub (m/s)"],
                                 y=df_aep["Cumulative Share of Expected Power"],
                                 mode="lines", name="Cumulative"))
    fig_aep = pastel_plotly_layout(fig_aep, "Cumulative Share of Expected Power vs Wind Speed")
    st.plotly_chart(fig_aep, use_container_width=True)

with g4:
    fig_cp = go.Figure()
    fig_cp.add_trace(go.Scatter(x=df_cp["TSR (λ)"], y=df_cp["Cp"], mode="lines", name="Cp(λ)"))
    fig_cp.add_hline(y=0.593, line_dash="dot", annotation_text="Betz Limit", annotation_position="top left")
    fig_cp = pastel_plotly_layout(fig_cp, f"Cp–TSR Curve (Pitch = {pitch_deg:.1f}°)")
    st.plotly_chart(fig_cp, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# -------------------- Reporting & Downloads --------------------
st.subheader("Outputs & Downloads")

# Summary table
summary = pd.DataFrame({
    "Metric": [
        "Rotor Diameter (m)", "Hub Height (m)", "Air Density (kg/m³)",
        "Cut-in / Rated / Cut-out (m/s)",
        "Rated Power",
        "Mean Wind Speed (m/s)",
        "Cp (max)",
        "Availability", "Other Losses",
        "Gross AEP (kWh/yr)", "Net AEP (kWh/yr)", "Capacity Factor",
        "Estimated LCOE (USD/kWh)"
    ],
    "Value": [
        f"{rotor_d:.1f}", f"{hub_h:.1f}", f"{rho:.3f}",
        f"{cut_in:.1f} / {rated_v:.1f} / {cut_out:.1f}",
        format_kw_mw(rated_power_w),
        f"{mean_wind:.2f}",
        f"{cp_opt:.3f}",
        f"{avail:.2%}", f"{other_losses:.1%}",
        f"{gross_aep_kwh:,.0f}", f"{net_aep_kwh:,.0f}", f"{cap_factor:.2%}",
        f"${lcoe:.3f}"
    ]
})
st.dataframe(summary, use_container_width=True, hide_index=True)

# Export CSV (power curve & pdf)
export_df = pd.DataFrame({
    "wind_speed_hub_ms": v_hub_grid,
    "power_kw": power_curve / 1000.0,
    "pdf": pdf
})
csv_buf = export_df.to_csv(index=False).encode("utf-8")
st.download_button("Download Power Curve & PDF (CSV)", data=csv_buf, file_name="wind_turbine_outputs.csv", mime="text/csv")

# Download figures as HTML bundle
def fig_to_html_bytes(fig_list, names):
    html_parts = []
    for fig, name in zip(fig_list, names):
        html_parts.append(f"<h3>{name}</h3>" + fig.to_html(full_html=False, include_plotlyjs='cdn'))
    html_doc = "<html><head><meta charset='utf-8'></head><body>" + "\n".join(html_parts) + "</body></html>"
    return html_doc.encode("utf-8")

fig_bytes = fig_to_html_bytes(
    [fig_power, fig_pdf, fig_aep, fig_cp],
    ["Power Curve", "Wind PDF", "Cumulative Expected Power", "Cp–TSR Curve"]
)
st.download_button("Download Plots (HTML)", data=fig_bytes, file_name="wind_turbine_plots.html", mime="text/html")

st.markdown('</div>', unsafe_allow_html=True)



# -------------------- Footer --------------------
st.markdown('<div class="footer">Made by Bilal Waseem — Wind Turbine Performance Predictor</div>', unsafe_allow_html=True)
