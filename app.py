import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from google import genai
from moteur_ia import charger_avec_cache, executer_pipeline_ia, mettre_a_jour_journal, recuperer_avis_brokers, calculer_regression_canaux, JOURNAL_FILE

st.set_page_config(layout="wide", page_title="Studio Trading IA SBF 120")
st.markdown(
    "<style>.stApp { background-color: #131722; color: #ffffff; }"
    " [data-testid='stMain'] p, [data-testid='stMain'] li, [data-testid='stMain'] span, [data-testid='stMain'] div { color: #ffffff !important; }"
    " [data-testid='stMetricDelta'] div, [data-testid='stMetricDelta'] span, [data-testid='stMetricDelta'] p, [data-testid='stMetricDelta'] svg { color: #000000 !important; fill: #000000 !important; font-weight: 700 !important; }"
    " [data-testid='stSidebar'] p, [data-testid='stSidebar'] span, [data-testid='stSidebar'] label, [data-testid='stSidebar'] h2 { color: #111827 !important; }"
    " [data-testid='stMetricLabel'] { color: #9ca3af !important; }"
    " [data-testid='stAlert'] p, [data-testid='stAlert'] div, [data-testid='stAlert'] span { color: #000000 !important; font-weight: 600 !important; }"
    " textarea, input, select { color: #111827 !important; }</style>",
    unsafe_allow_html=True,
)

NOMS_SBF120 = {
    "AC.PA": "Accor", "ACA.PA": "Credit Agricole", "AF.PA": "Air France-KLM", "AI.PA": "Air Liquide",
    "AIR.PA": "Airbus", "ALD.PA": "Ayvens", "ALO.PA": "Alstom", "AM.PA": "Dassault Aviation",
    "AMUN.PA": "Amundi", "APAM.PA": "Aperam", "ARG.PA": "Argan", "ATE.PA": "Alten",
    "ATO.PA": "Atos", "AKE.PA": "Arkema", "BVI.PA": "Bureau Veritas", "BB.PA": "BIC",
    "BEN.PA": "Beneteau", "BIM.PA": "BioMerieux", "BNP.PA": "BNP Paribas", "BOL.PA": "Bollore",
    "CA.PA": "Carrefour", "CAP.PA": "Capgemini", "CARM.PA": "Carmila", "CO.PA": "Casino",
    "COFA.PA": "Coface", "COV.PA": "Covivio", "CS.PA": "AXA", "DBG.PA": "Derichebourg",
    "DEC.PA": "JCDecaux", "DG.PA": "Vinci", "DSY.PA": "Dassault Systemes", "EDEN.PA": "Edenred",
    "EL.PA": "EssilorLuxottica", "ELIOR.PA": "Elior Group", "ELIS.PA": "Elis", "EN.PA": "Bouygues",
    "ENGI.PA": "Engie", "ERA.PA": "Eramet", "ERF.PA": "Eurofins Scientific", "ETL.PA": "Eutelsat",
    "EUR.PA": "Eurazeo", "FDJ.PA": "FDJ United", "FGR.PA": "Eiffage", "FNAC.PA": "Fnac Darty",
    "FR.PA": "Valeo", "FRVIA.PA": "Forvia", "GFC.PA": "Gecina", "GET.PA": "Getlink",
    "GLE.PA": "Societe Generale", "GTT.PA": "GTT", "HO.PA": "Thales", "ICAD.PA": "Icade",
    "IDP.PA": "ID Logistics", "ILD.PA": "Iliad", "IMB.PA": "Imerys", "INF.PA": "Infotel",
    "IPN.PA": "Ipsen", "IPS.PA": "Ipsos", "JCQ.PA": "Jacquet Metals", "KER.PA": "Kering",
    "LI.PA": "Klepierre", "LR.PA": "Legrand", "LSS.PA": "Lectra", "MC.PA": "LVMH",
    "MDM.PA": "Maisons du Monde", "MF.PA": "Wendel", "MGIC.PA": "MGI Digital", "ML.PA": "Michelin",
    "MMT.PA": "Metropole TV (M6)", "MRN.PA": "Mersen", "MT.AS": "ArcelorMittal", "NEX.PA": "Nexans",
    "NK.PA": "Imerys", "NXI.PA": "Nexity", "OPM.PA": "OPmobility", "OR.PA": "L'Oreal",
    "ORA.PA": "Orange", "ORP.PA": "Emeis (Orpea)", "PARP.PA": "Partouche", "PEUG.PA": "Peugeot Invest",
    "PHARM.PA": "Equasens", "PLX.PA": "Pluxee", "POM.PA": "Plastic Omnium", "PUB.PA": "Publicis",
    "RCO.PA": "Remy Cointreau", "RNO.PA": "Renault", "RI.PA": "Pernod Ricard", "RMS.PA": "Hermes",
    "RUI.PA": "Rubis", "RXL.PA": "Rexel", "SAF.PA": "Safran", "SAN.PA": "Sanofi",
    "SBT.PA": "Oeneo", "SCR.PA": "SCOR", "SDG.PA": "Synergie", "SEB.PA": "Groupe SEB",
    "SESG.PA": "SES", "SGO.PA": "Saint-Gobain", "SK.PA": "SEB", "SOI.PA": "Soitec",
    "SOP.PA": "Sopra Steria", "SPIE.PA": "SPIE", "STLAP.PA": "Stellantis", "STMPA.PA": "STMicroelectronics",
    "SU.PA": "Schneider Electric", "SW.PA": "Sodexo", "TE.PA": "Technip Energies", "TEP.PA": "Teleperformance",
    "TFI.PA": "TF1", "TRI.PA": "Trigano", "TTE.PA": "TotalEnergies", "UBI.PA": "Ubisoft",
    "URW.PA": "Unibail-Rodamco", "VCT.PA": "Vicat", "VIE.PA": "Veolia", "VIRP.PA": "Virbac",
    "VIV.PA": "Vivendi", "VK.PA": "Vallourec", "VRLA.PA": "Verallia", "WLN.PA": "Worldline"
}
SBF_120 = list(NOMS_SBF120.keys())
if "ticker_actif" not in st.session_state:
    st.session_state.ticker_actif = "VK.PA"
if "auto_warren" not in st.session_state:
    st.session_state.auto_warren = False

default_fmp = st.secrets.get("API_FMP", "") if hasattr(st, "secrets") else ""
default_gemini = st.secrets.get("API_GEMINI", "") if hasattr(st, "secrets") else ""

st.sidebar.header("1. Cles API")
api_fmp = st.sidebar.text_input("Cle API FMP", value=default_fmp, type="password")
api_gemini = st.sidebar.text_input("Cle API Gemini", value=default_gemini, type="password")

st.sidebar.header("2. Laboratoire IA (ON / OFF)")
opt_ml_rsi = st.sidebar.toggle("ML RSI Lorentzian k-NN (Zeiierman)", value=True)
if opt_ml_rsi:
    ml_rsi_len = st.sidebar.slider("Base RSI Length (ML)", 5, 30, 14)
    ml_k = st.sidebar.slider("Voisins k (Analog Count)", 3, 25, 8)
    ml_mem = st.sidebar.slider("Memoire ML (bars)", 150, 1000, 500, step=50)
else:
    ml_rsi_len, ml_k, ml_mem = 14, 8, 500

opt_reg = st.sidebar.toggle("Canal Regression (+/-1 et +/-2)", value=True)
periode_reg = st.sidebar.slider("Periode Regression (jours)", 30, 1000, 100)
opt_swing = st.sidebar.toggle("Detecteur Sommets / Creux (Swing)", value=True)
sensibilite_swing = st.sidebar.slider("Sensibilite Creux / Sommets", 1, 10, 5)
opt_mm2_12 = st.sidebar.toggle("Filtre Moyennes 2j / 12j", value=True)
opt_pea = st.sidebar.toggle("Mode PEA (Achat seul, sans Short)", value=True)
opt_squeeze = st.sidebar.toggle("Detecteur Squeeze / Breakout", value=True)
opt_triple = st.sidebar.toggle("Triple Barrier (TP avant SL)", value=True)
opt_cac = st.sidebar.toggle("Filtre & Force Relative CAC 40", value=True)
opt_meta = st.sidebar.toggle("Meta-Labeling (Double filtre)", value=False)
opt_journal = st.sidebar.toggle("Journal de suivi reel (CSV)", value=True)

options_ia = {
    "USE_ML_RSI": opt_ml_rsi, "ML_RSI_LEN": ml_rsi_len, "ML_K": ml_k, "ML_MEM": ml_mem,
    "SWING_PIVOTS": opt_swing, "SENSIBILITE_SWING": sensibilite_swing,
    "CROISEMENT_2_12": opt_mm2_12, "MODE_PEA": opt_pea,
    "SQUEEZE_BOLLINGER": opt_squeeze, "TRIPLE_BARRIER": opt_triple,
    "FILTRE_CAC40": opt_cac, "META_LABELING": opt_meta,
}

st.sidebar.header("3. Reglages & Risque")
seuil_confiance = st.sidebar.slider("Seuil de confiance (%)", 50, 85, 62) / 100.0
horizon = st.sidebar.slider("Horizon (jours)", 2, 10, 5)
capital = st.sidebar.number_input("Capital (€)", value=5000, step=500)
risque_pct = st.sidebar.slider("Risque max / trade (%)", 0.5, 5.0, 1.0, 0.5)
frais_pct = st.sidebar.number_input("Frais + TTF (%)", value=0.40) / 100.0

tab1, tab2, tab3 = st.tabs(["📈 Analyse & Mini-WarrenAI", "🔍 Scanner SBF 120", "📒 Journal de Performance Reelle"])
with tab1:
    col_s1, col_s2, col_s3 = st.columns([2, 1, 2])
    with col_s1:
        idx_def = SBF_120.index(st.session_state.ticker_actif) if st.session_state.ticker_actif in SBF_120 else 0
        choix_sbf = st.selectbox("Action SBF 120 :", SBF_120, index=idx_def, format_func=lambda x: f"{x} - {NOMS_SBF120.get(x, x)}")
    with col_s2:
        ticker_libre = st.text_input("Ou autre ticker :", "")
    with col_s3:
        tf_labels = {"15 min": "15m", "1 heure": "1h", "4 heures": "4h", "1 jour": "1d", "1 semaine": "1wk", "1 mois": "1mo"}
        choix_tf = st.selectbox("Unite de temps :", list(tf_labels.keys()), index=3)
        intervalle_choisi = tf_labels[choix_tf]

    if ticker_libre.strip():
        symbole = ticker_libre.strip().upper()
    else:
        symbole = choix_sbf
        st.session_state.ticker_actif = choix_sbf

    nom_complet = NOMS_SBF120.get(symbole, symbole)
    st.subheader(f"📊 {nom_complet} ({symbole}) — {choix_tf}")

    df_raw = charger_avec_cache(symbole, api_fmp, intervalle=intervalle_choisi)
    if df_raw is None or len(df_raw) < 30:
        st.error(f"Données insuffisantes pour {symbole} en {choix_tf}.")
        st.stop()

    df, proba_actuelle, cac_haussier = executer_pipeline_ia(df_raw, api_fmp, horizon, seuil_confiance, options_ia)
    avis_brokers = recuperer_avis_brokers(symbole, api_fmp)

    if opt_cac and not cac_haussier:
        st.warning("🛡️ FILTRE CAC 40 ACTIF : L'indice ^FCHI est sous sa MM200. Achats IA stricts suspendus.")

    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df["time"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="Cours", increasing_line_color="#26a69a", decreasing_line_color="#ef5350"))
    fig.add_trace(go.Scatter(x=df["time"], y=df["EMA_2"], mode="lines", name="EMA 2", line=dict(color="#00E5FF", width=1.2)))
    fig.add_trace(go.Scatter(x=df["time"], y=df["EMA_12"], mode="lines", name="EMA 12", line=dict(color="#FFD600", width=1.5)))

    if opt_ml_rsi and "ML_ST" in df.columns:
        fig.add_trace(go.Scatter(x=df["time"], y=df["ML_ST"], mode="lines", name="ML Supertrend", line=dict(color="#3b82f6", width=1.8)))
        ml_l = df[(df["ML_LONG"] == 1) & (df["ML_LONG"].shift(1) != 1)]
        ml_s = df[(df["ML_SHORT"] == 1) & (df["ML_SHORT"].shift(1) != 1)]
        fig.add_trace(go.Scatter(x=ml_l["time"], y=ml_l["low"] * 0.96, mode="markers+text", name="ML RSI Long (L)", text=["L"] * len(ml_l), textposition="bottom center", marker=dict(symbol="diamond", size=10, color="#00e676")))
        fig.add_trace(go.Scatter(x=ml_s["time"], y=ml_s["high"] * 1.04, mode="markers+text", name="ML RSI Short (S)", text=["S"] * len(ml_s), textposition="top center", marker=dict(symbol="diamond", size=10, color="#ff1744")))

    if opt_reg:
        reg = calculer_regression_canaux(df, periode_reg)
        fig.add_trace(go.Scatter(x=reg["times"], y=reg["mid"], mode="lines", name="Regression", line=dict(color="#ffffff", width=1.5, dash="dash")))
        fig.add_trace(go.Scatter(x=reg["times"], y=reg["up1"], mode="lines", name="Hausse +1σ", line=dict(color="#ff9800", width=1, dash="dot")))
        fig.add_trace(go.Scatter(x=reg["times"], y=reg["up2"], mode="lines", name="Hausse +2σ", line=dict(color="#ef5350", width=1.5)))
        fig.add_trace(go.Scatter(x=reg["times"], y=reg["dn1"], mode="lines", name="Baisse -1σ", line=dict(color="#4caf50", width=1, dash="dot")))
        fig.add_trace(go.Scatter(x=reg["times"], y=reg["dn2"], mode="lines", name="Baisse -2σ", line=dict(color="#00e676", width=1.5)))

    achats = df[df["signal"] == 1]
    ventes = df[df["signal"] == -1]
    fig.add_trace(go.Scatter(x=achats["time"], y=achats["low"] * 0.985, mode="markers+text", name="IA BUY", text=["BUY"] * len(achats), textposition="bottom center", marker=dict(symbol="triangle-up", size=12, color="#26a69a")))
    fig.add_trace(go.Scatter(x=ventes["time"], y=ventes["high"] * 1.015, mode="markers+text", name="IA SELL", text=["SELL"] * len(ventes), textposition="top center", marker=dict(symbol="triangle-down", size=12, color="#ef5350")))

    if opt_swing and "SWING_BUY" in df.columns:
        creux = df[df["SWING_BUY"] == 1]
        sommets = df[df["SWING_SELL"] == 1]
        fig.add_trace(go.Scatter(x=creux["time"], y=creux["low"] * 0.97, mode="markers+text", name="CREUX", text=["CREUX"] * len(creux), textposition="bottom center", marker=dict(symbol="circle", size=11, color="#00E676", line=dict(color="#ffffff", width=1.5))))
        fig.add_trace(go.Scatter(x=sommets["time"], y=sommets["high"] * 1.03, mode="markers+text", name="SOMMET", text=["SOMMET"] * len(sommets), textposition="top center", marker=dict(symbol="circle", size=11, color="#FF1744", line=dict(color="#ffffff", width=1.5))))

    if intervalle_choisi in ["15m", "1h", "4h"]:
        axe_x = dict(type="category", nticks=15, tickangle=-45, tickfont=dict(color="#ffffff"), showgrid=True, gridcolor="#1f2937")
    else:
        axe_x = dict(type="date", dtick="M1" if intervalle_choisi == "1d" else "M3", tickformat="%b %Y", tickangle=-45, tickfont=dict(color="#ffffff"), showgrid=True, gridcolor="#1f2937")

    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#131722", plot_bgcolor="#131722",
        font=dict(color="#ffffff", size=12),
        xaxis_rangeslider_visible=False, height=500, margin=dict(l=10, r=10, t=30, b=60),
        xaxis=axe_x, yaxis=dict(tickfont=dict(color="#ffffff"), showgrid=True, gridcolor="#1f2937"),
        legend=dict(font=dict(color="#ffffff"))
    )
    st.plotly_chart(fig, use_container_width=True)

    if opt_ml_rsi and "ML_RSI" in df.columns:
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=df["time"], y=df["ML_RSI"], mode="lines", name="ML RSI (Lorentzian)", line=dict(color="#38bdf8", width=2)))
        fig_rsi.add_trace(go.Scatter(x=df["time"], y=df["ML_RSI_SIG"], mode="lines", name="Signal Line (SMA 14)", line=dict(color="#e3b13a", width=1.5)))
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="#ef5350")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="#26a69a")
        fig_rsi.update_layout(
            template="plotly_dark", paper_bgcolor="#131722", plot_bgcolor="#131722",
            font=dict(color="#ffffff", size=11), height=220, margin=dict(l=10, r=10, t=20, b=40),
            xaxis=axe_x, yaxis=dict(range=[0, 100], tickfont=dict(color="#ffffff"), showgrid=True, gridcolor="#1f2937"),
            legend=dict(font=dict(color="#ffffff"))
        )
        st.plotly_chart(fig_rsi, use_container_width=True)
    test_wf = df.dropna(subset=["proba_ia"]).copy()
    test_wf["ret_marche"] = test_wf["close"].pct_change().fillna(0)
    test_wf["position"] = test_wf["position_simulee"].shift(1).fillna(0)
    test_wf["ret_net"] = (test_wf["position"] * test_wf["ret_marche"]) - (test_wf["position"].diff().abs().fillna(0) * (frais_pct / 2))

    perf_ia = (1 + test_wf["ret_net"]).prod() - 1
    trades = test_wf[test_wf["position"] != 0]
    win_rate = (trades["ret_net"] > 0).mean() if len(trades) > 0 else 0

    dernier = df.iloc[-1]
    dist_sl = 2 * dernier["ATR"]
    sl, tp = dernier["close"] - dist_sl, dernier["close"] + (3 * dernier["ATR"])
    nb_actions = int((capital * (risque_pct / 100.0)) // dist_sl) if dist_sl > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rendement Net Walk-Forward", f"{perf_ia:.2%}")
    c2.metric("Win Rate Net", f"{win_rate:.1%}")
    c3.metric("Proba IA / ML RSI Conf", f"{proba_actuelle:.1%}", f"ML Conf: {dernier.get('ML_CONF', 0):.0f}%" if opt_ml_rsi else None)
    c4.metric("Position PEA Conseillée", f"{nb_actions} actions ({nb_actions * dernier['close']:.0f} €)", f"SL: {sl:.2f} | TP: {tp:.2f}")

    st.markdown("### 🏦 Consensus des Analystes & Brokers")
    txt_brokers = "Consensus Brokers non disponible."
    if avis_brokers and avis_brokers.get("cible_moy"):
        c_moy = avis_brokers["cible_moy"]
        potentiel = ((c_moy / dernier["close"]) - 1) * 100
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Avis Brokers", avis_brokers["reco"], f"{avis_brokers['nb']} analystes")
        b2.metric("Objectif Moyen", f"{c_moy:.2f} €", f"{potentiel:+.1f}% vs cours")
        b3.metric("Objectif Bas", f"{avis_brokers['cible_basse']:.2f} €" if avis_brokers["cible_basse"] else "N/A")
        b4.metric("Objectif Haut", f"{avis_brokers['cible_haute']:.2f} €" if avis_brokers["cible_haute"] else "N/A")
        txt_brokers = f"Avis Brokers: {avis_brokers['reco']} ({avis_brokers['nb']} analystes), Objectif moyen {c_moy:.2f}€ ({potentiel:+.1f}%)."
    else:
        st.info("ℹ️ Aucun objectif de cours analyste publié pour ce titre.")

    if api_gemini:
        q_user = st.chat_input(f"Interroge Mini-WarrenAI sur {nom_complet}...")
        if q_user or st.session_state.auto_warren:
            question_finale = q_user if q_user else f"Fais-moi une analyse complète d'achat/vente sur {nom_complet} ({symbole}) en {choix_tf} en intégrant le ML RSI Lorentzian, les avis brokers et les niveaux SL/TP."
            st.session_state.auto_warren = False
            with st.chat_message("assistant"):
                with st.spinner(f"Analyse de {nom_complet} par Mini-WarrenAI..."):
                    try:
                        client = genai.Client(api_key=api_gemini.strip())
                        prompt = f"Analyse {nom_complet} ({symbole}, TF {choix_tf}) : Cours {dernier['close']:.2f}€, EMA2/12 {dernier['EMA_2']:.2f}/{dernier['EMA_12']:.2f}, ML RSI {dernier.get('ML_RSI', 50):.1f} (Conf {dernier.get('ML_CONF', 0):.0f}%), Proba IA {proba_actuelle:.1%}, Creux {dernier.get('SWING_BUY', 0)}, Sommet {dernier.get('SWING_SELL', 0)}, {txt_brokers}, SL {sl:.2f}€, TP {tp:.2f}€. Question : {question_finale}"
                        rep = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
                        st.markdown(rep.text)
                    except Exception as e:
                        st.error(f"Détail Gemini : {e}")
with tab2:
    mode_scan = st.radio("Périmètre du scan :", ["Top 20 CAC 40 (Rapide ~10s)", "Tout le SBF 120 (~45s)", "Liste personnalisée"], horizontal=True)
    if mode_scan == "Top 20 CAC 40 (Rapide ~10s)":
        tickers_scan = ["MC.PA", "TTE.PA", "AIR.PA", "SAN.PA", "OR.PA", "BNP.PA", "SU.PA", "AI.PA", "SAF.PA", "DG.PA", "CS.PA", "CAP.PA", "RMS.PA", "KER.PA", "ENGI.PA", "ACA.PA", "GLE.PA", "SGO.PA", "VIE.PA", "VK.PA"]
    elif mode_scan == "Tout le SBF 120 (~45s)":
        tickers_scan = SBF_120
    else:
        txt_perso = st.text_area("Tickers séparés par des virgules :", "VK.PA, MC.PA, TTE.PA, NVDA")
        tickers_scan = [t.strip().upper() for t in txt_perso.split(",") if t.strip()]

    if st.button(f"🚀 Lancer le Scanner ({len(tickers_scan)} actions)"):
        res_list, alertes_journal = list(), list()
        barre = st.progress(0)
        for i, t in enumerate(tickers_scan):
            df_t = charger_avec_cache(t, api_fmp)
            if df_t is not None and len(df_t) > 100:
                df_t, p_h, _ = executer_pipeline_ia(df_t, api_fmp, horizon, seuil_confiance, options_ia)
                d = df_t.iloc[-1]
                sl_t, tp_t = d["close"] - 2 * d["ATR"], d["close"] + 3 * d["ATR"]
                swing_txt = "🟢 CREUX" if d.get("SWING_BUY", 0) == 1 else ("🔴 SOMMET" if d.get("SWING_SELL", 0) == 1 else "-")
                res_list.append({"Ticker": t, "Entreprise": NOMS_SBF120.get(t, t), "Proba IA (%)": round(p_h * 100, 1), "ML RSI": round(d.get("ML_RSI", 50), 1), "Pivot": swing_txt, "Cours": round(d["close"], 2), "EMA 2/12": "🟢" if d["EMA_2"] > d["EMA_12"] else "🔴", "SL": round(sl_t, 2), "TP": round(tp_t, 2)})
                if p_h >= seuil_confiance or (opt_swing and d.get("SWING_BUY", 0) == 1):
                    alertes_journal.append({"Ticker": t, "Prix": d["close"], "SL": sl_t, "TP": tp_t, "Proba": p_h})
            barre.progress((i + 1) / len(tickers_scan))
        if res_list:
            st.session_state.df_scan_res = pd.DataFrame(res_list).sort_values(by=["Pivot", "Proba IA (%)"], ascending=[False, False]).reset_index(drop=True)
            if opt_journal and alertes_journal:
                mettre_a_jour_journal(api_fmp, alertes_journal)
                st.success(f"📒 {len(alertes_journal)} opportunité(s) enregistrée(s) dans le Journal !")

    if "df_scan_res" in st.session_state and not st.session_state.df_scan_res.empty:
        st.info("👆 Clique sur la case à gauche d'une ligne du tableau pour afficher son graphique et l'avis automatique de Mini-WarrenAI dans le 1er onglet.")
        selection = st.dataframe(st.session_state.df_scan_res, use_container_width=True, on_select="rerun", selection_mode="single-row")
        if selection and len(selection.selection.rows) > 0:
            ligne_idx = selection.selection.rows[0]
            ticker_choisi = st.session_state.df_scan_res.iloc[ligne_idx]["Ticker"]
            nom_choisi = st.session_state.df_scan_res.iloc[ligne_idx]["Entreprise"]
            st.session_state.ticker_actif = ticker_choisi
            st.session_state.auto_warren = True
            st.success(f"✅ {nom_choisi} ({ticker_choisi}) chargé ! Cliquez sur l'onglet '📈 Analyse & Mini-WarrenAI' en haut à gauche.")

with tab3:
    st.subheader("📒 Suivi Réel des Alertes IA")
    if opt_journal:
        if st.button("🔄 Actualiser les résultats"):
            df_journal = mettre_a_jour_journal(api_fmp)
        elif os.path.exists(JOURNAL_FILE):
            df_journal = pd.read_csv(JOURNAL_FILE)
        else:
            df_journal = pd.DataFrame()
        if not df_journal.empty:
            clos = df_journal[df_journal["Statut"] != "EN COURS"]
            taux_reussite = (clos["Statut"] == "GAGNE (TP)").mean() if len(clos) > 0 else 0
            j1, j2, j3 = st.columns(3)
            j1.metric("Total Alertes", len(df_journal))
            j2.metric("Trades Clotures", len(clos))
            j3.metric("Win Rate Reel", f"{taux_reussite:.1%}")
            st.dataframe(df_journal, use_container_width=True)
        else:
            st.info("Aucune alerte enregistrée.")
    else:
        st.warning("Active l'option 'Journal de suivi reel (CSV)' dans le menu de gauche.")
