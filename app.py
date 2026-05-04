import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    * { font-family: 'Inter', sans-serif; }
    
    .main { background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%); }
    
    .stApp { background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%); }
    
    .hero-title {
        font-size: 2.5rem; font-weight: 800; text-align: center;
        background: linear-gradient(90deg, #00d2ff, #3a7bd5, #00d2ff);
        background-size: 200% auto;
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        animation: shine 3s linear infinite;
        margin-bottom: 0;
    }
    @keyframes shine { to { background-position: 200% center; } }
    
    .hero-sub {
        text-align: center; color: #8892b0; font-size: 1.1rem;
        font-weight: 300; margin-top: 0;
    }
    
    .metric-card {
        background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px; padding: 20px; text-align: center;
        backdrop-filter: blur(10px); transition: transform 0.3s, box-shadow 0.3s;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 32px rgba(0,210,255,0.15);
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #00d2ff; }
    .metric-label { font-size: 0.85rem; color: #8892b0; text-transform: uppercase; letter-spacing: 1px; }
    
    .fraud-alert {
        background: linear-gradient(135deg, #ff416c, #ff4b2b);
        border-radius: 16px; padding: 24px; text-align: center;
        color: white; font-size: 1.5rem; font-weight: 700;
        box-shadow: 0 8px 32px rgba(255,65,108,0.3);
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0%, 100% { box-shadow: 0 8px 32px rgba(255,65,108,0.3); }
        50% { box-shadow: 0 8px 48px rgba(255,65,108,0.5); }
    }
    
    .safe-alert {
        background: linear-gradient(135deg, #11998e, #38ef7d);
        border-radius: 16px; padding: 24px; text-align: center;
        color: white; font-size: 1.5rem; font-weight: 700;
        box-shadow: 0 8px 32px rgba(56,239,125,0.3);
    }
    
    .risk-badge {
        display: inline-block; padding: 6px 18px; border-radius: 20px;
        font-weight: 600; font-size: 0.9rem; letter-spacing: 1px;
    }
    .risk-low { background: #38ef7d22; color: #38ef7d; border: 1px solid #38ef7d; }
    .risk-medium { background: #f9d42322; color: #f9d423; border: 1px solid #f9d423; }
    .risk-high { background: #ff416c22; color: #ff416c; border: 1px solid #ff416c; }
    .risk-critical { background: #ff000033; color: #ff0000; border: 1px solid #ff0000; }
    
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,0.05); border-radius: 10px;
        color: #8892b0; padding: 10px 24px; font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #00d2ff, #3a7bd5) !important;
        color: white !important;
    }
    
    .winner-card {
        background: linear-gradient(135deg, #667eea, #764ba2);
        border-radius: 16px; padding: 20px; text-align: center;
        color: white; font-weight: 700; font-size: 1.2rem;
    }
    
    div[data-testid="stSidebar"] {
        background: rgba(15,12,41,0.95);
        border-right: 1px solid rgba(255,255,255,0.1);
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD DATA
# ============================================================
@st.cache_resource
def load_data():
    return joblib.load('models/dashboard_data.pkl')

data = load_data()

# ============================================================
# HEADER
# ============================================================
st.markdown('<h1 class="hero-title">Credit Card Fraud Detection</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">AI-Powered Real-Time Fraud Analysis with Random Forest & XGBoost</p>', unsafe_allow_html=True)

# Top KPI cards
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'''<div class="metric-card">
        <div class="metric-value">{data["dataset_shape"][0]:,}</div>
        <div class="metric-label">Total Transactions</div>
    </div>''', unsafe_allow_html=True)
with c2:
    st.markdown(f'''<div class="metric-card">
        <div class="metric-value">{data["total_fraud"]}</div>
        <div class="metric-label">Fraud in Test Set</div>
    </div>''', unsafe_allow_html=True)
with c3:
    st.markdown(f'''<div class="metric-card">
        <div class="metric-value">{data["rf_roc_auc"]:.4f}</div>
        <div class="metric-label">RF ROC-AUC</div>
    </div>''', unsafe_allow_html=True)
with c4:
    st.markdown(f'''<div class="metric-card">
        <div class="metric-value">{data["xgb_roc_auc"]:.4f}</div>
        <div class="metric-label">XGB ROC-AUC</div>
    </div>''', unsafe_allow_html=True)

st.markdown("---")

# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Real-Time Predictor",
    "📊 Model Performance",
    "🧬 Feature Importance",
    "🎯 Threshold Tuning"
])

# ============================================================
# TAB 1: REAL-TIME FRAUD PREDICTOR
# ============================================================
with tab1:
    st.markdown("### 🔍 Real-Time Fraud Prediction")
    st.markdown("Enter transaction feature values to get instant fraud predictions from both models.")
    
    top_features = data['top_features']
    all_features = data['all_features']
    
    st.markdown(f"**Using Top {len(top_features)} Important Features:** `{', '.join(top_features)}`")
    
    # Input form
    with st.form("prediction_form"):
        cols = st.columns(3)
        feature_values = {}
        for i, feat in enumerate(top_features):
            with cols[i % 3]:
                feature_values[feat] = st.number_input(
                    f"{feat}", value=0.0, step=0.1,
                    format="%.4f", key=f"input_{feat}"
                )
        
        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
        with col_btn2:
            predict_btn = st.form_submit_button("🚀 Predict Fraud", use_container_width=True)
    
    if predict_btn:
        # Build full feature vector (zeros for non-top features)
        input_array = np.zeros(len(all_features))
        for feat, val in feature_values.items():
            idx = all_features.index(feat)
            input_array[idx] = val
        input_df = pd.DataFrame([input_array], columns=all_features)
        
        # Predict with both models
        rf_model = data['rf_model']
        xgb_model = data['xgb_model']
        
        rf_prob  = rf_model.predict_proba(input_df)[0][1]
        xgb_prob = xgb_model.predict_proba(input_df)[0][1]
        avg_prob = (rf_prob + xgb_prob) / 2
        
        # Risk level
        if avg_prob < 0.3:
            risk, risk_class = "LOW RISK", "risk-low"
        elif avg_prob < 0.5:
            risk, risk_class = "MEDIUM RISK", "risk-medium"
        elif avg_prob < 0.7:
            risk, risk_class = "HIGH RISK", "risk-high"
        else:
            risk, risk_class = "CRITICAL RISK", "risk-critical"
        
        is_fraud = avg_prob >= 0.5
        
        # Display result
        st.markdown("---")
        if is_fraud:
            st.markdown('<div class="fraud-alert">⚠️ FRAUD DETECTED</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="safe-alert">✅ TRANSACTION SAFE</div>', unsafe_allow_html=True)
        
        st.markdown(f'<p style="text-align:center;margin-top:12px;"><span class="risk-badge {risk_class}">{risk}</span></p>', unsafe_allow_html=True)
        
        # Model probabilities
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f'''<div class="metric-card">
                <div class="metric-value">{rf_prob:.2%}</div>
                <div class="metric-label">Random Forest</div>
            </div>''', unsafe_allow_html=True)
        with col2:
            st.markdown(f'''<div class="metric-card">
                <div class="metric-value">{xgb_prob:.2%}</div>
                <div class="metric-label">XGBoost</div>
            </div>''', unsafe_allow_html=True)
        with col3:
            st.markdown(f'''<div class="metric-card">
                <div class="metric-value">{avg_prob:.2%}</div>
                <div class="metric-label">Average Probability</div>
            </div>''', unsafe_allow_html=True)
        
        # Gauge chart
        fig_gauge = make_subplots(rows=1, cols=2, specs=[[{'type':'indicator'},{'type':'indicator'}]])
        fig_gauge.add_trace(go.Indicator(
            mode="gauge+number", value=rf_prob*100, title={'text': 'Random Forest'},
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': '#3a7bd5'},
                   'steps': [{'range': [0, 30], 'color': 'rgba(56, 239, 125, 0.2)'},
                             {'range': [30, 50], 'color': 'rgba(249, 212, 35, 0.2)'},
                             {'range': [50, 70], 'color': 'rgba(255, 65, 108, 0.2)'},
                             {'range': [70, 100], 'color': 'rgba(255, 0, 0, 0.2)'}],
                   'threshold': {'line': {'color': 'white', 'width': 2}, 'value': 50}}
        ), row=1, col=1)
        fig_gauge.add_trace(go.Indicator(
            mode="gauge+number", value=xgb_prob*100, title={'text': 'XGBoost'},
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': '#ff8c00'},
                   'steps': [{'range': [0, 30], 'color': 'rgba(56, 239, 125, 0.2)'},
                             {'range': [30, 50], 'color': 'rgba(249, 212, 35, 0.2)'},
                             {'range': [50, 70], 'color': 'rgba(255, 65, 108, 0.2)'},
                             {'range': [70, 100], 'color': 'rgba(255, 0, 0, 0.2)'}],
                   'threshold': {'line': {'color': 'white', 'width': 2}, 'value': 50}}
        ), row=1, col=2)
        fig_gauge.update_layout(
            height=300, paper_bgcolor='rgba(0,0,0,0)', font_color='white',
            margin=dict(t=80, b=20, l=40, r=40)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

# ============================================================
# TAB 2: MODEL PERFORMANCE
# ============================================================
with tab2:
    st.markdown("### 📊 Model Performance Comparison")
    
    # Metrics table
    metrics_data = {
        'Metric': ['ROC-AUC', 'PR-AUC', 'Precision (0.5)', 'Recall (0.5)', 'F1 (0.5)'],
        'Random Forest': [
            data['rf_roc_auc'],
            data['rf_pr_auc'],
            data['thresh_df'].loc[data['thresh_df']['Threshold']==0.5, 'RF_Precision'].values[0],
            data['thresh_df'].loc[data['thresh_df']['Threshold']==0.5, 'RF_Recall'].values[0],
            data['thresh_df'].loc[data['thresh_df']['Threshold']==0.5, 'RF_F1'].values[0],
        ],
        'XGBoost': [
            data['xgb_roc_auc'],
            data['xgb_pr_auc'],
            data['thresh_df'].loc[data['thresh_df']['Threshold']==0.5, 'XGB_Precision'].values[0],
            data['thresh_df'].loc[data['thresh_df']['Threshold']==0.5, 'XGB_Recall'].values[0],
            data['thresh_df'].loc[data['thresh_df']['Threshold']==0.5, 'XGB_F1'].values[0],
        ]
    }
    mdf = pd.DataFrame(metrics_data)
    mdf['Winner'] = mdf.apply(lambda r: '🏆 RF' if r['Random Forest'] > r['XGBoost'] else '🏆 XGB', axis=1)
    st.dataframe(mdf.style.format({'Random Forest': '{:.4f}', 'XGBoost': '{:.4f}'}),
                 use_container_width=True, hide_index=True)
    
    # Confusion matrices
    col1, col2 = st.columns(2)
    for col, name, cm, color in [
        (col1, 'Random Forest', data['rf_cm'], 'Blues'),
        (col2, 'XGBoost', data['xgb_cm'], 'Oranges')
    ]:
        with col:
            labels = ['Non-Fraud', 'Fraud']
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm, x=labels, y=labels, text=cm, texttemplate='%{text}',
                colorscale=color, showscale=False,
                textfont={'size': 18, 'color': 'white'}
            ))
            fig_cm.update_layout(
                title=f'Confusion Matrix - {name}',
                xaxis_title='Predicted', yaxis_title='Actual',
                height=350, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='white', margin=dict(t=50, b=50)
            )
            st.plotly_chart(fig_cm, use_container_width=True)
    
    # ROC & PR curves
    col1, col2 = st.columns(2)
    with col1:
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=data['rf_fpr'], y=data['rf_tpr'], mode='lines',
            name=f'RF (AUC={data["rf_roc_auc"]:.4f})', line=dict(color='#3a7bd5', width=3)))
        fig_roc.add_trace(go.Scatter(x=data['xgb_fpr'], y=data['xgb_tpr'], mode='lines',
            name=f'XGB (AUC={data["xgb_roc_auc"]:.4f})', line=dict(color='#ff8c00', width=3)))
        fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines',
            name='Random', line=dict(color='gray', dash='dash', width=1)))
        fig_roc.update_layout(
            title='ROC Curve', xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate', height=400,
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='white', legend=dict(x=0.5, y=0.05)
        )
        st.plotly_chart(fig_roc, use_container_width=True)
    
    with col2:
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(x=data['rf_recall_curve'], y=data['rf_precision_curve'],
            mode='lines', name=f'RF (PR-AUC={data["rf_pr_auc"]:.4f})',
            line=dict(color='#3a7bd5', width=3)))
        fig_pr.add_trace(go.Scatter(x=data['xgb_recall_curve'], y=data['xgb_precision_curve'],
            mode='lines', name=f'XGB (PR-AUC={data["xgb_pr_auc"]:.4f})',
            line=dict(color='#ff8c00', width=3)))
        baseline = data['total_fraud'] / data['total_test']
        fig_pr.add_hline(y=baseline, line_dash='dash', line_color='gray',
                         annotation_text=f'No Skill ({baseline:.4f})')
        fig_pr.update_layout(
            title='Precision-Recall Curve', xaxis_title='Recall',
            yaxis_title='Precision', height=400,
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='white', legend=dict(x=0.5, y=0.05)
        )
        st.plotly_chart(fig_pr, use_container_width=True)

# ============================================================
# TAB 3: FEATURE IMPORTANCE
# ============================================================
with tab3:
    st.markdown("### 🧬 Feature Importance Analysis")
    
    fi = data['feature_importances']
    top = data['top_features']
    
    # Bar chart
    colors = ['#00d2ff' if f in top else '#2c3e50' for f in fi.index]
    fig_fi = go.Figure(go.Bar(
        x=fi.values, y=fi.index, orientation='h',
        marker_color=colors, text=fi.values.round(4), textposition='outside',
        textfont={'size': 10, 'color': 'white'}
    ))
    fig_fi.update_layout(
        title='Feature Importance (Random Forest) — Highlighted = Selected for Prediction',
        height=700, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='white', yaxis=dict(autorange='reversed'),
        xaxis_title='Importance Score', margin=dict(l=60, r=100)
    )
    st.plotly_chart(fig_fi, use_container_width=True)
    
    # Selected features info
    st.markdown(f"**Selected Features (above mean threshold):** {len(top)} out of {len(fi)}")
    sel_df = pd.DataFrame({
        'Feature': top,
        'Importance': [fi[f] for f in top],
        'Rank': list(range(1, len(top)+1))
    })
    st.dataframe(sel_df.style.format({'Importance': '{:.4f}'}),
                 use_container_width=True, hide_index=True)
    
    # Correlation heatmap
    st.markdown("### Correlation Heatmap")
    corr = data['corr_matrix']
    fig_corr = go.Figure(data=go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale='RdBu_r', zmid=0, showscale=True
    ))
    fig_corr.update_layout(
        title='Feature Correlation Matrix', height=600,
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='white'
    )
    st.plotly_chart(fig_corr, use_container_width=True)

# ============================================================
# TAB 4: THRESHOLD TUNING
# ============================================================
with tab4:
    st.markdown("### 🎯 Interactive Threshold Tuning")
    st.markdown("Adjust the decision threshold to see how it impacts fraud detection performance.")
    
    tdf = data['thresh_df']
    
    # Model selector
    model_choice = st.radio("Select Model:", ["Random Forest", "XGBoost"], horizontal=True)
    prefix = "RF_" if model_choice == "Random Forest" else "XGB_"
    color = '#3a7bd5' if model_choice == "Random Forest" else '#ff8c00'
    
    # Threshold slider
    threshold = st.slider(
        "Decision Threshold", min_value=0.05, max_value=0.95,
        value=0.50, step=0.05, format="%.2f"
    )
    
    # Get metrics at selected threshold
    row = tdf[tdf['Threshold'] == round(threshold, 2)]
    if len(row) > 0:
        row = row.iloc[0]
        prec  = row[f'{prefix}Precision']
        rec   = row[f'{prefix}Recall']
        f1    = row[f'{prefix}F1']
        caught= int(row[f'{prefix}Caught'])
        missed= int(row[f'{prefix}Missed'])
        fa    = int(row[f'{prefix}FalseAlarms'])
    else:
        prec = rec = f1 = 0.0
        caught = missed = fa = 0
    
    # Live KPI cards
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    for col, label, val, fmt in [
        (c1, 'Precision', prec, '{:.2%}'),
        (c2, 'Recall', rec, '{:.2%}'),
        (c3, 'F1 Score', f1, '{:.4f}'),
        (c4, 'Frauds Caught', caught, '{}'),
        (c5, 'Missed Frauds', missed, '{}'),
        (c6, 'False Alarms', fa, '{}'),
    ]:
        with col:
            st.markdown(f'''<div class="metric-card">
                <div class="metric-value">{fmt.format(val)}</div>
                <div class="metric-label">{label}</div>
            </div>''', unsafe_allow_html=True)
    
    st.markdown("")
    
    # Threshold vs metrics chart
    fig_thresh = go.Figure()
    fig_thresh.add_trace(go.Scatter(
        x=tdf['Threshold'], y=tdf[f'{prefix}Precision'], mode='lines+markers',
        name='Precision', line=dict(color='#2ecc71', width=3)))
    fig_thresh.add_trace(go.Scatter(
        x=tdf['Threshold'], y=tdf[f'{prefix}Recall'], mode='lines+markers',
        name='Recall', line=dict(color='#e74c3c', width=3)))
    fig_thresh.add_trace(go.Scatter(
        x=tdf['Threshold'], y=tdf[f'{prefix}F1'], mode='lines+markers',
        name='F1 Score', line=dict(color=color, width=3)))
    fig_thresh.add_vline(x=threshold, line_dash='dash', line_color='white',
                         annotation_text=f'Selected: {threshold:.2f}')
    fig_thresh.update_layout(
        title=f'{model_choice}: Precision / Recall / F1 vs Threshold',
        xaxis_title='Threshold', yaxis_title='Score',
        height=450, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='white', yaxis_range=[0, 1.05]
    )
    st.plotly_chart(fig_thresh, use_container_width=True)
    
    # Caught vs Missed bar
    col1, col2 = st.columns(2)
    with col1:
        fig_bar = go.Figure(data=[
            go.Bar(name='Caught', x=['Frauds'], y=[caught], marker_color='#38ef7d'),
            go.Bar(name='Missed', x=['Frauds'], y=[missed], marker_color='#ff416c'),
        ])
        fig_bar.update_layout(
            title='Frauds Caught vs Missed', barmode='stack', height=300,
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='white'
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    
    with col2:
        # Explanation
        st.markdown(f"""
        **How Threshold Works:**
        
        - **Lower threshold** (e.g., 0.2): Flags more transactions as fraud → **Higher Recall** (catches more fraud) but **Lower Precision** (more false alarms)
        - **Higher threshold** (e.g., 0.8): Only flags high-confidence fraud → **Higher Precision** but may **miss some frauds**
        - **Current threshold ({threshold:.2f})**: Catching **{caught}/{data['total_fraud']}** frauds with **{fa}** false alarms
        """)

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("### 🛡️ About This Dashboard")
    st.markdown("""
    This dashboard demonstrates a **Credit Card Fraud Detection** system built with:
    
    - **Random Forest** Classifier
    - **XGBoost** Classifier
    - **SMOTE** for class balancing
    - **Threshold Tuning** for optimization
    
    ---
    
    **Key Outcomes:**
    
    1. ✅ Detects rare fraud (0.17%) with high precision
    2. ✅ Minimizes missed frauds (false negatives)
    3. ✅ Balances accuracy with user experience
    
    ---
    
    **Dataset:** 284,807 credit card transactions with 492 fraud cases.
    """)
    
    st.markdown("---")
    st.markdown("**Built with** Streamlit + Plotly")
