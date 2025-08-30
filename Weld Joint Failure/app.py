# app.py
"""
Weld Joint Failure Explorer — Streamlit app (no sidebar)
Visualizes stress distribution around a weld toe and stress along the weld line.
Requirements:
    pip install streamlit plotly numpy pandas
Run:
    streamlit run app.py
"""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ---------------- Page config ----------------
st.set_page_config(page_title="Weld Joint Failure Explorer", layout="wide", page_icon="🛠️")

# ---------------- Custom CSS (dark-teal theme, no white background) ----------------
st.markdown(
    """
    <style>
    :root {
      --bg: #0f1724;        /* deep indigo-blue */
      --card: #102233;      /* slightly lighter card */
      --accent: #07b7a8;    /* teal accent */
      --accent2: #1e90ff;   /* blue accent */
      --text: #e6f2f1;      /* light text */
      --muted: #9fb7b3;
    }
    /* Page background */
    [data-testid="stAppViewContainer"] {
      background: linear-gradient(180deg, var(--bg), #071020 80%);
      color: var(--text);
      min-height: 100vh;
      padding-top: 1.2rem;
      font-family: "Segoe UI", Roboto, sans-serif;
    }
    /* Card boxes (controls, plots) */
    .card {
      background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
      border: 1px solid rgba(255,255,255,0.04);
      border-radius: 12px;
      padding: 14px;
      box-shadow: 0 8px 24px rgba(2,6,23,0.6);
    }
    /* Big animated heading (red requested earlier — using accent + subtle animation) */
    .big-heading {
      font-size: 7rem;
      font-weight: 800;
      text-align: center;
      color: #ffff4d; 
      letter-spacing: 0.4px;
      margin-bottom: 6px;
      animation: floatTitle 1.8s ease-in-out infinite;
      text-decoration: underline;                /* underline */

  display: inline-block;                     /* keeps underline + border tight */
    }
    @keyframes floatTitle {
      0% { transform: translateY(0px); text-shadow: 0 0 0 rgba(0,0,0,0.0); }
      50% { transform: translateY(-4px); text-shadow: 0 8px 28px rgba(255,77,77,0.12); }
      100% { transform: translateY(0px); text-shadow: 0 0 0 rgba(0,0,0,0.0); }
    }
    .subtitle { text-align:center; color:var(--muted); margin-bottom:14px; }
    /* Inline controls row */
    .controls-row { display:flex; gap:12px; flex-wrap:wrap; align-items:center; justify-content:center; margin-bottom:12px; }
    /* Buttons */
    .stButton>button {
      background: linear-gradient(90deg,var(--accent), var(--accent2));
      color: white;
      border-radius: 10px;
      padding: 8px 14px;
      font-weight:700;
      border: none;
      box-shadow: 0 8px 20px rgba(0,0,0,0.45);
      transition: transform .12s ease, box-shadow .12s ease;
    }
    .stButton>button:hover { transform: translateY(-3px) scale(1.02); box-shadow: 0 14px 30px rgba(2,10,20,0.6); }
    /* Small muted text */
    .muted { color: var(--muted); font-size:13px; }
    /* Footer */
    .footer { text-align:center; color:white; margin-top:18px; font-weight:700; }
    /* Make plotly background match */
    .js-plotly-plot .plotly .main-svg { background: rgba(0,0,0,0) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- Heading & Features ----------------
st.markdown("<div class='big-heading'>Weld Joint Failure Explorer</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Visualize weld stress distributions and analyze stress along the weld toe — fast, interactive, and educational.</div>", unsafe_allow_html=True)

st.markdown("### Features")
st.markdown(
    """
- Realistic stress concentration visualization around a weld toe (heatmap-style).  
- Adjustable global load, weld toe radius, and notch severity to study how geometry affects stresses.  
- Interactive Plotly heatmap + line plot for stress along weld toe.  
- Clear explanations under each graph to help interpretation and reporting.  
- Light (but not white) modern theme with animated heading and polished layout.
"""
)
st.markdown("</div>", unsafe_allow_html=True)

# ---------------- Controls (no sidebar) ----------------
st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
controls_col = st.container()
with controls_col:
    # Arrange sliders & inputs in columns (no sidebar)
    c1, c2, c3, c4 = st.columns([1,1,1,1])
    with c1:
        applied_stress = st.slider("Applied tensile stress σ₀ (MPa)", min_value=10.0, max_value=400.0, value=120.0, step=5.0)
    with c2:
        weld_toe_radius = st.slider("Weld toe radius r (mm)", min_value=0.2, max_value=6.0, value=1.0, step=0.1)
    with c3:
        notch_severity = st.slider("Notch severity factor ", min_value=0.0, max_value=1.0, value=0.55, step=0.01)
    with c4:
        plate_width = st.selectbox("Plate width (mm)", options=[100, 150, 200, 300], index=2)

st.markdown("<div style='height:7px'></div>", unsafe_allow_html=True)
st.markdown("<div class='muted'>Tip: increase notch severity and decrease weld toe radius to see pronounced stress concentrations. Use the 'Regenerate' button if you want a fresh random micro-perturbation pattern.</div>", unsafe_allow_html=True)
regen = st.button("Regenerate (random micro-perturbations)")
st.markdown("</div>", unsafe_allow_html=True)

# ---------------- Synthetic stress field generation ----------------
def generate_stress_field(plate_w=200.0, plate_h=120.0, nx=240, ny=160,
                          sigma0=120.0, toe_r_mm=1.0, notch_sev=0.6, seed=None):
    """
    Create a synthetic 2D stress field representing a plate with a weld at the center-right edge.
    - plate_w, plate_h in mm
    - sigma0: applied far-field tensile stress (MPa)
    - toe_r_mm: weld toe radius in mm (affects stress concentration)
    - notch_sev: 0..1 scales the Kt stress magnification
    Returns: X(mm), Y(mm), von_mises(MPa), stress_along_toe (sampled)
    """
    if seed is None:
        seed = 0
    rng = np.random.default_rng(seed)
    # grid in mm
    x = np.linspace(0, plate_w, nx)
    y = np.linspace(-plate_h/2, plate_h/2, ny)
    X, Y = np.meshgrid(x, y)

    # Base uniform far-field stress (sigma_x)
    sigma_x = np.full_like(X, sigma0, dtype=float)  # MPa

    # Weld toe located at x ~ 0.7*plate_w (arbitrary), along mid-height
    toe_cx = 0.72 * plate_w
    toe_cy = 0.0
    # distance from toe center
    dist = np.sqrt((X - toe_cx)**2 + (Y - toe_cy)**2) + 1e-6

    # Stress concentration factor model: Kt ~ 1 + alpha*(1/r)^beta scaled by notch severity
    # Use toe_r_mm in denominator to raise Kt when radius is small.
    alpha = 1.6  # tuning constant
    beta = 0.7
    Kt = 1.0 + notch_sev * alpha * (1.0 / (1.0 + toe_r_mm * 0.5)) ** beta
    # decay of hotspot with distance (gaussian)
    hotspot = np.exp(-(dist/(3.5*toe_r_mm + 1.0))**2)
    # local magnification
    local_mag = 1.0 + (Kt - 1.0) * hotspot

    # random micro-perturbation to simulate weld geometry roughness
    micro = 1.0 + 0.06 * notch_sev * rng.standard_normal(size=X.shape)
    if regen:
        micro = 1.0 + 0.06 * notch_sev * rng.standard_normal(size=X.shape)

    # combine
    sigma_x_local = sigma_x * local_mag * micro

    # Introduce bending-like gradient to show asymmetry (makes visualization realistic)
    bend = 1.0 + 0.12 * (Y / (plate_h/2))  # small linear variation across height
    sigma_x_local *= (0.92 * bend + 0.08)

    # assume plane stress, sigma_y small, tau_xy small -> von Mises approx ~ |sigma_x_local|
    von_mises = np.abs(sigma_x_local)

    # Build a sample along the weld toe: take points around toe center (y sweep at fixed x ~ toe_cx + toe_r)
    toe_x = toe_cx + toe_r_mm * 0.8
    # sample along small arc (line across height)
    ys = np.linspace(-plate_h/2, plate_h/2, 300)
    xs = np.full_like(ys, toe_x)
    # Interpolate sigma along this line
    from scipy.interpolate import RegularGridInterpolator # type: ignore
    interp = RegularGridInterpolator((y, x), von_mises)
    pts = np.vstack([ys, xs]).T
    sigma_along_toe = interp(pts)

    return X, Y, von_mises, xs, ys, sigma_along_toe

# We use scipy for interpolation. If not installed, provide a lightweight fallback.
scipy_available = True
try:
    import scipy # type: ignore
    from scipy.interpolate import RegularGridInterpolator # type: ignore
except Exception:
    scipy_available = False

# Generate field with safe fallback if scipy missing
try:
    # set plate dimensions based on selection
    plate_width = float(plate_width)  # mm
    plate_height = 120.0
    seed_val = np.random.SeedSequence().entropy % 100000 if regen else 42
    if scipy_available:
        X, Y, von_mises, xs_line, ys_line, sigma_line = generate_stress_field(
            plate_w=plate_width, plate_h=plate_height,
            nx=320, ny=220,
            sigma0=applied_stress, toe_r_mm=weld_toe_radius,
            notch_sev=notch_severity, seed=int(seed_val)
        )
    else:
        # Fallback: simpler array generation and sample using nearest-neighbor
        nx, ny = 320, 220
        x = np.linspace(0, plate_width, nx)
        y = np.linspace(-plate_height/2, plate_height/2, ny)
        X, Y = np.meshgrid(x, y)
        dist = np.sqrt((X - 0.72*plate_width)**2 + (Y - 0.0)**2) + 1e-6
        alpha = 1.6; beta = 0.7
        Kt = 1.0 + notch_severity * alpha * (1.0 / (1.0 + weld_toe_radius * 0.5)) ** beta
        hotspot = np.exp(-(dist/(3.5*weld_toe_radius + 1.0))**2)
        local_mag = 1.0 + (Kt - 1.0) * hotspot
        von_mises = np.abs(applied_stress * local_mag)
        # sample along straight vertical at x ~ toe_x
        toe_x = 0.72*plate_width + weld_toe_radius*0.8
        ys_line = np.linspace(-plate_height/2, plate_height/2, 300)
        xs_line = np.full_like(ys_line, toe_x)
        # nearest neighbor sampling
        xi = np.searchsorted(x, xs_line.clip(x.min(), x.max()))
        yi = (np.linspace(0, ny-1, len(ys_line))).astype(int)
        xi = np.clip(xi, 0, nx-1)
        sigma_line = von_mises[yi, xi]

except Exception as err:
    st.error(f"Failed to generate stress field: {err}")
    st.stop()

# ---------------- Plot 1: Stress Heatmap ----------------
st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
st.markdown("### 1) Stress Distribution Heatmap (von Mises-like)", unsafe_allow_html=True)
try:
    # Convert to MPa grid and axes (mm)
    x_axis = X[0, :]
    y_axis = Y[:, 0]

    heat = go.Figure(data=go.Heatmap(
        z=von_mises,
        x=x_axis, y=y_axis,
        colorscale='Turbo',
        colorbar=dict(title="Stress (MPa)"),
        zmin=np.nanmin(von_mises), zmax=np.nanpercentile(von_mises, 99)
    ))

    # annotate approximate weld location
    toe_x = 0.72 * plate_width
    heat.add_shape(type="line",
                   x0=toe_x, x1=toe_x, y0=y_axis.min(), y1=y_axis.max(),
                   line=dict(color="#ffffff", width=1, dash="dash"), opacity=0.35)
    heat.update_layout(
        xaxis_title="x (mm)",
        yaxis_title="y (mm)",
        height=520,
        margin=dict(l=40, r=20, t=30, b=40),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(text="Stress Heatmap around Weld Toe", x=0.01, xanchor="left")
    )
    st.plotly_chart(heat, use_container_width=True, config={"displaylogo": False})
except Exception as e:
    st.error(f"Plotting heatmap failed: {e}")

# Explanation for Graph 1
st.markdown("""
**Explanation (Heatmap)**  
- The heatmap shows a von Mises–like stress field (MPa) on a plate with a weld toe near the vertical dashed line.  
- Brighter/hotter colors indicate higher stresses; the peak near the weld toe represents a stress concentration.  
- `Applied tensile stress σ₀` is the far-field load; `weld toe radius` and `notch severity` control how sharp and strong the hotspot is.
""", unsafe_allow_html=True)

# ---------------- Plot 2: Stress Along Weld Toe ----------------
st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
st.markdown("### 2) Stress along Weld Toe (line plot)", unsafe_allow_html=True)

try:
    # Build dataframe for line
    df_line = pd.DataFrame({"x_mm": xs_line, "y_mm": ys_line, "stress_MPa": sigma_line})
    # Identify peak
    idx_peak = int(np.nanargmax(df_line["stress_MPa"]))
    peak_x = df_line.loc[idx_peak, "x_mm"]
    peak_y = df_line.loc[idx_peak, "y_mm"]
    peak_stress = df_line.loc[idx_peak, "stress_MPa"]

    line_fig = go.Figure()
    line_fig.add_trace(go.Scatter(x=df_line["y_mm"], y=df_line["stress_MPa"],
                                  mode="lines", name="Stress along weld (MPa)",
                                  line=dict(color="#ff6b6b", width=3)))
    line_fig.add_trace(go.Scatter(x=[peak_y], y=[peak_stress],
                                  mode="markers+text", name="Peak stress",
                                  marker=dict(size=10, color="#00fff0"),
                                  text=[f"Peak: {peak_stress:.1f} MPa"], textposition="top center"))
    line_fig.update_layout(
        xaxis_title="Position along weld (mm, vertical)",
        yaxis_title="Stress (MPa)",
        template="plotly_dark",
        height=420,
        margin=dict(l=40, r=20, t=30, b=40),
    )
    st.plotly_chart(line_fig, use_container_width=True, config={"displaylogo": False})
except Exception as e:
    st.error(f"Plotting line chart failed: {e}")

# Explanation for Graph 2
st.markdown(f"""
**Explanation (Line Plot)**  
- The plot shows stress (MPa) sampled along a line close to the weld toe (vertical position on the plate).  
- Peak stress ≈ **{peak_stress:.2f} MPa** at position y ≈ **{peak_y:.2f} mm** (relative to plate center).  
- Use this curve to estimate stress concentration factors (K_t ≈ peak / applied), local fatigue risk, and where to inspect or smooth geometry.
""", unsafe_allow_html=True)

# ---------------- Additional Notes / Interpretation ----------------
st.markdown("### How this helps (practical use-cases)")
st.markdown("""
- **Designers & welders** can evaluate how weld toe geometry affects peak stresses and decide whether to add toe grinding, peening, or larger radii.  
- **Inspectors** can identify likely failure initiation zones for NDT focus (ultrasonic, magnetic particle, dye penetrant) near the toe.  
- **Students & trainers** can visualize how geometry changes influence stress concentration and fatigue life estimates.  
- **Engineers** can use the peak stress to estimate an approximate stress concentration factor:  
  `K_t ≈ σ_peak / σ₀` and feed it to fatigue design checks or FEA validation.
""", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

# ---------------- Footer ----------------
st.markdown("<div class='footer'>Made by Bilal Waseem</div>", unsafe_allow_html=True)
