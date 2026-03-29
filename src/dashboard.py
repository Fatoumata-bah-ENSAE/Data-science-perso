import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# ============================================================
# CONFIGURATION DE LA PAGE
# ============================================================
st.set_page_config(
    page_title="Mobile Money Segmentation",
    page_icon="💰",
    layout="wide"
)

st.title("💰 Mobile Money — Segmentation des Transactions")
st.markdown("Dashboard interactif — Projet Data Science | PaySim Dataset")
st.markdown("---")

# ============================================================
# CHARGEMENT DES DONNÉES ET DU MODÈLE
# ============================================================
@st.cache_data
def load_data():
    df = pd.read_csv('data/processed/paysim_segmented.csv')
    return df

@st.cache_resource
def load_model():
    model = joblib.load('models/kmeans_k5.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return model, scaler

df = load_data()
model, scaler = load_model()

# Couleurs par segment
COLORS = {
    'Retraits massifs': '#D85A30',
    'Micro-paiements': '#378ADD',
    'Paiements tout-ou-rien': '#7F77DD',
    'Dépôts rechargement': '#1D9E75',
    'Transferts haut risque': '#E24B4A'
}

# ============================================================
# SIDEBAR — FILTRES
# ============================================================
st.sidebar.header("🔧 Filtres")

segments = st.sidebar.multiselect(
    "Segments",
    options=df['segment_name'].unique(),
    default=df['segment_name'].unique()
)

min_amount, max_amount = st.sidebar.slider(
    "Plage de montant (log)",
    min_value=float(df['log_amount'].min()),
    max_value=float(df['log_amount'].max()),
    value=(float(df['log_amount'].min()), float(df['log_amount'].max())),
    step=0.5
)

time_filter = st.sidebar.radio(
    "Période",
    options=["Toutes", "Jour uniquement", "Nuit uniquement"]
)

df_filtered = df[
    (df['segment_name'].isin(segments)) &
    (df['log_amount'] >= min_amount) &
    (df['log_amount'] <= max_amount)
]

if time_filter == "Jour uniquement":
    df_filtered = df_filtered[df_filtered['is_night'] == 0]
elif time_filter == "Nuit uniquement":
    df_filtered = df_filtered[df_filtered['is_night'] == 1]

# ============================================================
# KPIs — LIGNE DU HAUT
# ============================================================
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Transactions", f"{len(df_filtered):,}")
with col2:
    st.metric("Segments actifs", f"{df_filtered['segment_name'].nunique()}")
with col3:
    fraud_rate = df_filtered['isFraud'].mean() * 100
    st.metric("Taux de fraude", f"{fraud_rate:.2f}%")
with col4:
    st.metric("Score Silhouette", "0.466")

st.markdown("---")

# ============================================================
# GRAPHIQUES — LIGNE 1
# ============================================================
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Répartition des segments")
    segment_counts = df_filtered['segment_name'].value_counts().reset_index()
    segment_counts.columns = ['Segment', 'Count']
    
    fig1 = px.pie(
        segment_counts, 
        names='Segment', 
        values='Count',
        color='Segment',
        color_discrete_map=COLORS,
        hole=0.4
    )
    fig1.update_layout(height=400, margin=dict(t=20, b=20, l=20, r=20))
    st.plotly_chart(fig1, width="stretch")

with col_right:
    st.subheader("Montant moyen par segment")
    amount_by_seg = df_filtered.groupby('segment_name')['log_amount'].mean().reset_index()
    amount_by_seg.columns = ['Segment', 'Montant moyen (log)']
    
    fig2 = px.bar(
        amount_by_seg,
        x='Segment',
        y='Montant moyen (log)',
        color='Segment',
        color_discrete_map=COLORS
    )
    fig2.update_layout(
        height=400, 
        showlegend=False,
        margin=dict(t=20, b=20, l=20, r=20),
        xaxis_tickangle=-30
    )
    st.plotly_chart(fig2, width="stretch")

# ============================================================
# GRAPHIQUES — LIGNE 2
# ============================================================
col_left2, col_right2 = st.columns(2)

with col_left2:
    st.subheader("Taux de fraude par segment")
    fraud_by_seg = df_filtered.groupby('segment_name')['isFraud'].mean().reset_index()
    fraud_by_seg.columns = ['Segment', 'Taux de fraude']
    fraud_by_seg['Taux de fraude'] = fraud_by_seg['Taux de fraude'] * 100
    
    fig3 = px.bar(
        fraud_by_seg,
        x='Segment',
        y='Taux de fraude',
        color='Segment',
        color_discrete_map=COLORS
    )
    fig3.update_layout(
        height=400,
        showlegend=False,
        yaxis_title="Taux de fraude (%)",
        margin=dict(t=20, b=20, l=20, r=20),
        xaxis_tickangle=-30
    )
    st.plotly_chart(fig3, width="stretch")

with col_right2:
    st.subheader("Profil détaillé par segment")
    
    selected_segment = st.selectbox(
        "Choisir un segment",
        options=df_filtered['segment_name'].unique()
    )
    
    seg_data = df_filtered[df_filtered['segment_name'] == selected_segment]
    
    profile = pd.DataFrame({
        'Métrique': [
            'Transactions',
            'Montant moyen (log)',
            'Compte vidé (%)',
            'Erreur de solde (%)',
            'Transaction nocturne (%)',
            'Vers marchand (%)',
            'Taux de fraude (%)'
        ],
        'Valeur': [
            f"{len(seg_data):,}",
            f"{seg_data['log_amount'].mean():.2f}",
            f"{seg_data['account_emptied'].mean()*100:.1f}%",
            f"{seg_data['has_balance_error'].mean()*100:.1f}%",
            f"{seg_data['is_night'].mean()*100:.1f}%",
            f"{seg_data['dest_is_merchant'].mean()*100:.1f}%",
            f"{seg_data['isFraud'].mean()*100:.3f}%"
        ]
    })
    
    st.dataframe(profile, width="stretch", hide_index=True)

# ============================================================
# SECTION PRÉDICTION
# ============================================================
st.markdown("---")
st.subheader("🔮 Prédire le segment d'une nouvelle transaction")

with st.form("prediction_form"):
    col_p1, col_p2, col_p3 = st.columns(3)
    
    with col_p1:
        p_type = st.selectbox("Type de transaction", 
                              ["CASH_IN", "CASH_OUT", "PAYMENT", "TRANSFER", "DEBIT"])
        p_amount = st.number_input("Montant", min_value=0.0, value=50000.0, step=1000.0)
        p_hour = st.slider("Heure de la journée", 0, 23, 14)
    
    with col_p2:
        p_balance = st.number_input("Solde avant transaction", min_value=0.0, value=100000.0, step=1000.0)
        p_merchant = st.selectbox("Destinataire", ["Client (C)", "Marchand (M)"])
    
    submitted = st.form_submit_button("🔍 Prédire le segment")
    
    if submitted:
        log_amount = np.log1p(p_amount)
        balance_ratio = p_amount / p_balance if p_balance > 0 else 0
        balance_ratio = min(balance_ratio, 10)
        account_emptied = 1 if (p_balance - p_amount) <= 0 else 0
        has_balance_error = 0
        is_night = 1 if p_hour >= 22 or p_hour <= 6 else 0
        dest_is_merchant = 1 if p_merchant == "Marchand (M)" else 0
        
        feature_cols = [
            'log_amount', 'balance_ratio_orig', 'account_emptied', 'has_balance_error',
            'hour_of_day', 'is_night', 'dest_is_merchant',
            'type_CASH_IN', 'type_CASH_OUT', 'type_DEBIT', 'type_PAYMENT', 'type_TRANSFER'
        ]
        
        features = pd.DataFrame([[
            log_amount, balance_ratio, account_emptied, has_balance_error,
            p_hour, is_night, dest_is_merchant,
            1 if p_type == "CASH_IN" else 0,
            1 if p_type == "CASH_OUT" else 0,
            1 if p_type == "DEBIT" else 0,
            1 if p_type == "PAYMENT" else 0,
            1 if p_type == "TRANSFER" else 0
        ]], columns=feature_cols)
        
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        
        segment_names = {
            0: 'Retraits massifs',
            1: 'Micro-paiements',
            2: 'Paiements tout-ou-rien',
            3: 'Dépôts rechargement',
            4: 'Transferts haut risque'
        }
        
        predicted_segment = segment_names[prediction]
        
        st.success(f"✅ Cette transaction appartient au segment : **{predicted_segment}**")

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown(
    "📊 *Projet réalisé par Fatoumata BAH — Formation Data Science* | "
    "Données : PaySim (Kaggle) | Modèle : K-Means K=5 (Silhouette : 0.466)"
)