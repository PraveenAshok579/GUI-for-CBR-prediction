# =============================================================================
#  CBR Screening Tool - binder-pozzolan stabilised soils  (Streamlit, v2)
#  Final model of the revised IJPRT manuscript (JPRT-D-26-00285R2)
#
#  Run:   streamlit run cbr_app.py
#  Needs: model_builder.py and 'CBR Data.xlsx' in this folder
#         (final_hyperparameters_final_v2.json is optional; the final settings are built in)
#  The model is trained once at start-up and cached, so no saved model file is needed.
#
#  Preliminary screening aid only. It does not replace laboratory CBR testing.
# =============================================================================
import io
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------- paths
from model_builder import build_bundle, find_files

try:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    APP_DIR = os.getcwd()

# ----------------------------------------------------------------------------- style
PRIMARY, ACCENT, INK, MUTED = "#1F4E5F", "#C8963E", "#1B262C", "#6B7780"
FONT = "Times New Roman, Georgia, serif"
# Indicative subgrade bands (CBR, %). Edit to match the bands used in your manuscript.
CLASSES = [(0, 2, "Unsuitable", "#C0392B"),
           (2, 5, "Poor", "#E67E22"),
           (5, 10, "Fair", "#D4AC0D"),
           (10, 20, "Good", "#27AE60"),
           (20, 1e9, "Very good", "#1E8449")]
LABELS = {"cement": ("Cementitious content", "%"), "ash": ("Ash content", "%"),
          "gravity": ("Specific gravity, G", "-"), "ll": ("Liquid limit, LL", "%"),
          "pl": ("Plastic limit, PL", "%"), "pi": ("Plasticity index, PI", "%"),
          "omc": ("Optimum moisture content, OMC", "%"), "mdd": ("Maximum dry density, MDD", "kN/m³")}
ALPHA = 0.10            # 90% intervals (the level reported in the manuscript)

st.set_page_config(page_title="CBR Screening Tool", page_icon="🧱", layout="wide")
st.markdown(f"""
<style>
.stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp button, .stApp h1, .stApp h2, .stApp h3,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"],
.stApp [data-baseweb="tab"] {{ font-family: {FONT} !important; }}
.stApp [data-testid="stIconMaterial"] {{ font-family: "Material Symbols Rounded" !important; }}
.block-container {{ padding-top: 1.2rem; max-width: 1250px; }}
.hero {{ background: linear-gradient(120deg, {PRIMARY} 0%, #2E6E7E 60%, #3E8A7E 100%);
         color: white; padding: 22px 28px; border-radius: 14px; margin-bottom: 14px; }}
.hero h1 {{ font-size: 1.85rem; margin: 0 0 4px 0; color: white; font-family: {FONT}; }}
.hero p  {{ margin: 0; opacity: .92; font-size: 1.0rem; }}
.chip {{ display:inline-block; background: rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.35);
         padding: 2px 10px; border-radius: 999px; margin: 8px 6px 0 0; font-size: .82rem; }}
.card {{ background: white; border: 1px solid #E3E8EA; border-radius: 12px; padding: 16px 18px;
         box-shadow: 0 1px 3px rgba(0,0,0,.05); height: 100%; }}
.card .lab {{ color: {MUTED}; font-size: .82rem; text-transform: uppercase; letter-spacing: .04em; }}
.card .val {{ color: {INK}; font-size: 2.0rem; font-weight: 700; line-height: 1.15; }}
.card .sub {{ color: {MUTED}; font-size: .85rem; }}
.badge {{ color: white; padding: 3px 11px; border-radius: 6px; font-weight: 700; font-size: .9rem; }}
.sect {{ color: {PRIMARY}; font-weight: 700; font-size: 1.08rem; border-bottom: 2px solid {ACCENT};
         padding-bottom: 3px; margin: 6px 0 10px 0; }}
.note {{ background:#F6F8F9; border-left: 4px solid {ACCENT}; padding: 10px 14px; border-radius: 6px;
         color: {INK}; font-size: .9rem; }}
div[data-testid="stMetricValue"] {{ font-family: {FONT}; }}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- model
@st.cache_resource(show_spinner="Training the final model (first start only, about 30 seconds)...")
def load_bundle(data_path, params_path):
    return build_bundle(data_path, params_path)


def key_of(name):
    n = name.lower()
    for k in ["cement", "ash", "gravity", "omc", "mdd"]:
        if k in n:
            return k
    for k in ["ll", "pl", "pi"]:
        if n.startswith(k):
            return k
    return n


def cbr_class(v):
    for lo, hi, name, col in CLASSES:
        if lo <= v < hi:
            return name, col
    return CLASSES[-1][2], CLASSES[-1][3]


def predict(B, X):
    """Point prediction, 90% conformal interval and applicability-domain status for rows of X."""
    X = np.asarray(X, dtype=float)
    pred = B["model"].predict(X)
    sig = np.maximum(B["diff"].predict(X), B["floor"])
    dist = B["nn"].kneighbors(B["scaler"].transform(X), n_neighbors=5)[0].mean(1)
    inside = dist <= B["d_thr"]
    hw = np.where(inside, B["q"][ALPHA]["norm"] * sig, B["q"][ALPHA]["split"])
    return pred, np.maximum(pred - hw, 0.0), pred + hw, inside, dist


def show_fig(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.plotly_chart(fig, use_container_width=True)


def show_df(df):
    try:
        st.dataframe(df, hide_index=True, width="stretch")
    except Exception:
        st.dataframe(df, hide_index=True, use_container_width=True)


def nice(f):
    return LABELS[key_of(f)][0]


def badge(text, colour):
    return f"<span class='badge' style='background:{colour}'>{text}</span>"


def card(label, value, sub=""):
    return f"<div class='card'><div class='lab'>{label}</div><div class='val'>{value}</div><div class='sub'>{sub}</div></div>"


def base_layout(fig, h=320, title=None):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      font=dict(family=FONT, size=13, color=INK), title=dict(text=title, x=0.01, font=dict(size=15)),
                      plot_bgcolor="white", paper_bgcolor="white",
                      legend=dict(orientation="h", y=-0.22, x=0))
    fig.update_xaxes(showline=True, linecolor="#9AA5AB", mirror=True, gridcolor="#EEF1F2", ticks="outside")
    fig.update_yaxes(showline=True, linecolor="#9AA5AB", mirror=True, gridcolor="#EEF1F2", ticks="outside")
    return fig


# ----------------------------------------------------------------------------- header
st.markdown("""
<div class="hero">
  <h1>CBR Screening Tool for Binder–Pozzolan Stabilised Soils</h1>
  <p>Uncertainty-aware gradient boosting model with normalized conformal prediction intervals and an applicability-domain check.</p>
  <span class="chip">Preliminary screening aid</span><span class="chip">90% conformal interval</span>
  <span class="chip">Internally validated · not a design tool</span>
</div>""", unsafe_allow_html=True)

DATA_PATH, PARAMS_PATH = find_files(APP_DIR)
if DATA_PATH is None:
    st.error("Data file not found. Place 'CBR Data.xlsx' in the same folder as cbr_app.py.")
    st.stop()
B = load_bundle(DATA_PATH, PARAMS_PATH)
F = B["features"]
K = {key_of(f): f for f in F}
info = B["info"]

# ----------------------------------------------------------------------------- sidebar: inputs
with st.sidebar:
    st.markdown("<div class='sect'>Input parameters</div>", unsafe_allow_html=True)
    vals = {}

    def num(k, step, fmt):
        f = K[k]
        lo, hi, med = B["train_min"][f], B["train_max"][f], B["train_median"][f]
        name, unit = LABELS[k]
        vals[f] = st.number_input(f"{name} ({unit})", value=float(med), step=step, format=fmt,
                                  help=f"Training range: {lo:g} to {hi:g} {unit}", key=k)

    st.caption("Mix design")
    num("cement", 0.5, "%.2f"); num("ash", 0.5, "%.2f")
    st.caption("Soil index properties")
    num("gravity", 0.01, "%.2f"); num("ll", 0.5, "%.1f"); num("pl", 0.5, "%.1f")
    vals[K["pi"]] = vals[K["ll"]] - vals[K["pl"]]
    st.markdown(f"<div class='note'>PI = LL − PL = <b>{vals[K['pi']]:.1f}%</b><br>"
                f"<span style='color:{MUTED}'>Computed, because the identity holds exactly in the training data.</span></div>",
                unsafe_allow_html=True)
    st.caption("Compaction characteristics")
    num("omc", 0.1, "%.2f"); num("mdd", 0.05, "%.2f")
    st.markdown("---")
    st.markdown(f"<span style='color:{MUTED};font-size:.85rem'>Model: {info['model']}<br>"
                f"Training mixes: {info['n_train']} · test mixes: {info['n_test']}<br>"
                f"Test R² = {info['test_R2']} · RMSE = {info['test_RMSE']}</span>", unsafe_allow_html=True)

if vals[K["pi"]] < 0:
    st.error("PL is larger than LL. Please check the Atterberg limits.")
    st.stop()

X0 = np.array([[vals[f] for f in F]], dtype=float)
pred, lo, hi, inside, dist = [a[0] for a in predict(B, X0)]
out_range = [f for f in F if not (B["train_min"][f] <= vals[f] <= B["train_max"][f])]
reliable = inside and not out_range

tab1, tab2, tab3 = st.tabs(["Single prediction", "Batch prediction", "Model and method"])

# ============================================================================= TAB 1
with tab1:
    name_p, col_p = cbr_class(pred)
    name_l, col_l = cbr_class(lo)
    c1, c2, c3, c4 = st.columns([1.1, 1.3, 1.1, 1.3])
    c1.markdown(card("Predicted CBR", f"{pred:.1f}%", "GBR point prediction"), unsafe_allow_html=True)
    c2.markdown(card("90% prediction interval", f"{lo:.1f} – {hi:.1f}%",
                     "normalized conformal" if inside else "split conformal (outside AD)"), unsafe_allow_html=True)
    c3.markdown(card("Indicative class", badge(name_p, col_p), "from predicted value"), unsafe_allow_html=True)
    c4.markdown(card("Conservative class", badge(name_l, col_l), "from 90% lower bound"), unsafe_allow_html=True)
    st.write("")

    if reliable:
        st.success(f"Inside the applicability domain. The input lies within the training range, and its mean distance "
                   f"to the five nearest training mixes ({dist:.2f}) is below the 95th-percentile limit ({B['d_thr']:.2f}).")
    else:
        msg = []
        if out_range:
            msg.append("outside the training range for " + ", ".join(nice(f) for f in out_range))
        if not inside:
            msg.append(f"far from the training mixes (5-NN distance {dist:.2f} > limit {B['d_thr']:.2f})")
        st.warning("Extrapolation: " + "; ".join(msg) + ". The wider split-conformal interval is shown, and it may "
                   "still not hold. Test this mix in the laboratory.")

    # --- Figure A: prediction on the subgrade scale
    xmax = max(60.0, hi * 1.15)
    figA = go.Figure()
    for j, (a, b_, nm, col) in enumerate(CLASSES):
        b_ = min(b_, xmax)
        if a >= xmax:
            continue
        figA.add_vrect(x0=a, x1=b_, fillcolor=col, opacity=0.12, line_width=0, layer="below")
        figA.add_annotation(x=(a + b_) / 2, y=1.38 if j % 2 == 0 else 1.25, text=f"<b>{nm}</b>", showarrow=False,
                            font=dict(size=11, color=col))
    figA.add_trace(go.Scatter(x=[lo, hi], y=[1, 1], mode="lines+markers", line=dict(color=PRIMARY, width=8),
                              marker=dict(symbol="line-ns", size=22, line=dict(width=3, color=PRIMARY)),
                              name="90% conformal interval", opacity=0.75))
    figA.add_trace(go.Scatter(x=[pred], y=[1], mode="markers", name="Predicted CBR",
                              marker=dict(size=16, color=ACCENT, line=dict(color=INK, width=1.5), symbol="diamond")))
    figA.update_yaxes(visible=False, range=[0.55, 1.45])
    figA.update_xaxes(title="CBR (%)", range=[0, xmax])
    st.markdown("<div class='sect'>Prediction on the indicative subgrade scale</div>", unsafe_allow_html=True)
    figA = base_layout(figA, 230)
    figA.update_layout(legend=dict(orientation="h", y=1.18, x=1, xanchor="right", yanchor="bottom"))
    show_fig(figA)

    colL, colR = st.columns(2)

    # --- Figure B: what-if curve over cementitious (or ash)
    with colL:
        st.markdown("<div class='sect'>What-if analysis for this soil</div>", unsafe_allow_html=True)
        var = st.radio("Vary", ["Cementitious content", "Ash content"], horizontal=True, label_visibility="collapsed")
        fk = K["cement"] if var.startswith("Cem") else K["ash"]
        grid = np.linspace(B["train_min"][fk], B["train_max"][fk], 60)
        XG = np.repeat(X0, len(grid), axis=0)
        XG[:, F.index(fk)] = grid
        pg, lg, hg, ig, _ = predict(B, XG)
        figB = go.Figure()
        figB.add_trace(go.Scatter(x=np.r_[grid, grid[::-1]], y=np.r_[hg, lg[::-1]], fill="toself",
                                  fillcolor="rgba(31,78,95,0.15)", line=dict(width=0), name="90% interval",
                                  hoverinfo="skip"))
        figB.add_trace(go.Scatter(x=grid, y=np.where(ig, pg, np.nan), mode="lines", name="Inside AD",
                                  line=dict(color=PRIMARY, width=3)))
        figB.add_trace(go.Scatter(x=grid, y=np.where(~ig, pg, np.nan), mode="lines", name="Outside AD",
                                  line=dict(color="#9AA5AB", width=3, dash="dot")))
        figB.add_trace(go.Scatter(x=[vals[fk]], y=[pred], mode="markers", name="Current mix",
                                  marker=dict(size=13, color=ACCENT, symbol="diamond", line=dict(color=INK, width=1))))
        figB.update_xaxes(title=f"{var} (%)")
        figB.update_yaxes(title="Predicted CBR (%)", rangemode="tozero")
        show_fig(base_layout(figB, 360))
        st.caption("Other inputs are held at the values entered. The response is model-based and associative.")

    # --- Figure C: input position within the training range
    with colR:
        st.markdown("<div class='sect'>Input position within the training data</div>", unsafe_allow_html=True)
        rows = []
        for f in F:
            lo_, hi_ = B["train_min"][f], B["train_max"][f]
            pos = (vals[f] - lo_) / (hi_ - lo_) if hi_ > lo_ else 0.5
            rows.append((LABELS[key_of(f)][0], pos, vals[f], lo_, hi_))
        rows = rows[::-1]
        figC = go.Figure()
        figC.add_trace(go.Bar(y=[r[0] for r in rows], x=[1.0] * len(rows), orientation="h",
                              marker_color="#E8EEF0", hoverinfo="skip", showlegend=False))
        figC.add_trace(go.Scatter(
            y=[r[0] for r in rows], x=[min(max(r[1], -0.08), 1.08) for r in rows], mode="markers",
            marker=dict(size=13, symbol="diamond",
                        color=[ACCENT if 0 <= r[1] <= 1 else "#C0392B" for r in rows], line=dict(color=INK, width=1)),
            text=[f"{r[2]:g} (range {r[3]:g} to {r[4]:g})" for r in rows], hoverinfo="text", showlegend=False))
        figC.update_xaxes(range=[-0.1, 1.1], tickvals=[0, 0.5, 1], ticktext=["min", "mid", "max"],
                          title="Relative position in training range")
        show_fig(base_layout(figC, 360))
        st.caption("Red markers lie outside the training range.")

    # --- Figure D: local attribution (shown only when the optional package shap is installed)
    try:
        import shap
    except ImportError:
        shap = None
    if shap is not None:
        try:
            @st.cache_resource
            def explainer(_m):
                return shap.TreeExplainer(_m)

            est = B["model"].named_steps["model"]
            Xi = B["model"].named_steps["imputer"].transform(X0)
            sv = explainer(est).shap_values(Xi)[0]
            base = float(np.ravel(explainer(est).expected_value)[0])
            order = np.argsort(np.abs(sv))
            names = [LABELS[key_of(F[i])][0] for i in order]
            figD = go.Figure(go.Bar(x=sv[order], y=names, orientation="h",
                                    marker_color=[PRIMARY if v > 0 else "#B0413E" for v in sv[order]],
                                    text=[f"{v:+.1f}" for v in sv[order]], textposition="outside"))
            figD.update_xaxes(title=f"SHAP contribution to predicted CBR (base value {base:.1f}%)", zeroline=True,
                              zerolinecolor=INK)
            st.markdown("<div class='sect'>Local attribution for this prediction</div>", unsafe_allow_html=True)
            show_fig(base_layout(figD, 330))
            st.caption("Attributions describe associations learned by the model, not causal effects. Because "
                       "PI = LL − PL, credit among LL, PL and PI is interchangeable; specific gravity acts largely "
                       "as a soil-type proxy.")
        except Exception:
            pass

    st.markdown("<div class='note'><b>Landfill use.</b> CBR describes bearing capacity only. Liner and cover "
                "suitability also needs hydraulic conductivity, desiccation cracking, leachate compatibility and "
                "durability tests, which this tool does not assess.</div>", unsafe_allow_html=True)

# ============================================================================= TAB 2
with tab2:
    st.markdown("<div class='sect'>Batch prediction</div>", unsafe_allow_html=True)
    st.write("Upload a CSV or Excel file with one mix per row. Column names must match the training inputs "
             "below. PI is recomputed from LL and PL.")
    tmpl = pd.DataFrame([{f: B["train_median"][f] for f in F}])
    st.download_button("Download input template (CSV)", tmpl.to_csv(index=False).encode(), "cbr_input_template.csv",
                       "text/csv")
    up = st.file_uploader("Input file", type=["csv", "xlsx"])
    if up is not None:
        try:
            df = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
            df.columns = [str(c).strip() for c in df.columns]
            miss = [f for f in F if f not in df.columns and key_of(f) != "pi"]
            if miss:
                st.error("Missing columns: " + ", ".join(miss))
            else:
                df[K["pi"]] = df[K["ll"]] - df[K["pl"]]
                p, l, h, ins_, d = predict(B, df[F].to_numpy(dtype=float))
                oor = ~((df[F] >= pd.Series(B["train_min"])) & (df[F] <= pd.Series(B["train_max"]))).all(1)
                res = df.copy()
                res["Predicted CBR (%)"] = p.round(2)
                res["90% lower (%)"] = l.round(2)
                res["90% upper (%)"] = h.round(2)
                res["Inside AD"] = ins_ & ~oor.to_numpy()
                res["Class (predicted)"] = [cbr_class(v)[0] for v in p]
                res["Class (lower bound)"] = [cbr_class(v)[0] for v in l]
                show_df(res)
                st.write(f"{len(res)} mixes; {int((~res['Inside AD']).sum())} outside the applicability domain.")
                buf = io.BytesIO()
                res.to_excel(buf, index=False)
                st.download_button("Download results (Excel)", buf.getvalue(), "cbr_predictions.xlsx",
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception as e:
            st.error(f"Could not read the file: {e}")

# ============================================================================= TAB 3
with tab3:
    a, b = st.columns(2)
    with a:
        st.markdown("<div class='sect'>Model</div>", unsafe_allow_html=True)
        s = info["settings"]
        st.markdown(f"""
- **Algorithm:** gradient boosting regressor (scikit-learn), median imputation in a pipeline
- **Settings:** {s.get('n_estimators')} trees, learning rate {s.get('learning_rate')}, max depth {s.get('max_depth')}
- **Selection:** one-standard-error rule on 5×5 repeated cross-validation (training set only)
- **Data:** {info['n_train']} training and {info['n_test']} held-out test mixes; 26 distinct soils
- **Test accuracy:** R² = {info['test_R2']}, RMSE = {info['test_RMSE']} CBR units
- **Training CBR range:** {B['cbr_range'][0]:.1f} to {B['cbr_range'][1]:.1f}%
""")
        st.markdown("<div class='sect'>Interval check on the held-out test set</div>", unsafe_allow_html=True)
        chk = pd.DataFrame(info["interval_check"])
        show_df(chk[chk["Nominal"] == "90%"])
    with b:
        st.markdown("<div class='sect'>Uncertainty and domain of use</div>", unsafe_allow_html=True)
        st.markdown(r"""
**Normalized conformal interval** (inside the applicability domain)

$$\hat{C}(x) = \hat{y}(x) \pm \hat{q}_N\,\hat{\sigma}(x)$$

where $\hat{\sigma}(x)$ is a difficulty model fitted to out-of-fold absolute residuals and $\hat{q}_N$ is the
conformal quantile of the normalized calibration scores.

**Split conformal interval** (outside the domain): $\hat{y}(x) \pm \hat{q}$, with a constant width.

**Applicability domain:** mean standardized distance to the five nearest training mixes below the 95th
percentile of training distances, and every input within its training range.
""")
        st.markdown("<div class='note'><b>Scope.</b> Internally validated on one laboratory database with a "
                    "sample-level split; not externally validated. Predictions apply to new mixes of similar soils "
                    "within the training ranges. Use the lower interval bound for acceptance decisions and verify "
                    "project-specific mixes in the laboratory.</div>", unsafe_allow_html=True)

st.markdown(f"<p style='text-align:center;color:{MUTED};font-size:.8rem;margin-top:18px'>"
            f"CBR Screening Tool · uncertainty-aware ensemble learning · scikit-learn {info['sklearn']}</p>",
            unsafe_allow_html=True)
