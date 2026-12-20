import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from google import genai
from moteur_ia import charger_avec_cache, executer_pipeline_ia, mettre_a_jour_journal, recuperer_avis_brokers, calculer_regression_canaux, auto_optimiser_ia, charger_top3, sauvegarder_top3, verifier_prochains_resultats, simuler_portefeuille_global, JOURNAL_FILE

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
vif "ticker_actif" not in st.session_state:
    st.session_state.ticker_actif = "VK.PA"
if "auto_warren" not in st.session_state:
    st.session_state.auto_warren = False
for k, v in [("cfg_h", 5), ("cfg_seuil", 62), ("cfg_atr", 1.5), ("cfg_sl", 2.0), ("cfg_tp", 3.0), ("cfg_ema_f", 2), ("cfg_ema_s", 12), ("cfg_depth", 3)]:
    if k not in st.session_state:
        st.session_state[k] = v

if "pending_cfg" in st.session_state and st.session_state["pending_cfg"] is not None:
    p = st.session_state.pop("pending_cfg")
    st.session_state["cfg_h"] = int(p["horizon"])
    st.session_state["cfg_seuil"] = int(round(p["seuil"] * 100))
    st.session_state["cfg_atr"] = float(p["mult_atr"])
    st.session_state["cfg_sl"] = float(p["mult_sl"])
    st.session_state["cfg_tp"] = float(p["mult_tp"])
    st.session_state["cfg_ema_f"] = int(p.get("ema_f", 2))
    st.session_state["cfg_ema_s"] = int(p.get("ema_s", 12))
    st.session_state["cfg_depth"] = int(p.get("max_depth", 3))

if "pending_ticker" in st.session_state and st.session_state["pending_ticker"] is not None:
    st.session_state["ticker_actif"] = st.session_state.pop("pending_ticker")

default_fmp = st.secrets.get("API_FMP", "") if hasattr(st, "secrets") else ""
default_gemini = st.secrets.get("API_GEMINI", "") if hasattr(st, "secrets") else ""

st.sidebar.header("1. Cles API & Affichage")
api_fmp = st.sidebar.text_input("Cle API FMP", value=default_fmp, type="password")
api_gemini = st.sidebar.text_input("Cle API Gemini", value=default_gemini, type="password")
mode_epure = st.sidebar.toggle("🎯 Uniquement Points Achat / Vente", value=False)

st.sidebar.header("2. Modules IA v4 (ON / OFF)")
opt_multi_train = st.sidebar.toggle("🌍 Entraînement Multi-Actions CAC 40", value=True)
opt_fractionne = st.sidebar.toggle("✂️ Sortie Fractionnée 50/50 + Supertrend", value=True)
opt_kelly = st.sidebar.toggle("⚖️ Allocation Kelly selon Confiance", value=True)
opt_earnings = st.sidebar.toggle("🛡️ Alerte Résultats Financiers (3j)", value=True)
opt_extremums = st.sidebar.toggle("IA Points Bas / Points Hauts", value=True)
opt_ml_rsi = st.sidebar.toggle("ML RSI Lorentzian k-NN", value=True)
opt_reg = st.sidebar.toggle("Canal Regression (+/-1 et +/-2)", value=True)
opt_swing = st.sidebar.toggle("Detecteur Sommets / Creux", value=True)
opt_mm2_12 = st.sidebar.toggle("Filtre Moyennes Mobiles", value=True)
opt_pea = st.sidebar.toggle("Mode PEA (Achat seul)", value=True)
opt_squeeze = st.sidebar.toggle("Detecteur Squeeze / Breakout", value=True)
opt_cac = st.sidebar.toggle("Filtre & Force Relative CAC 40", value=True)
opt_journal = st.sidebar.toggle("Journal de suivi reel (CSV)", value=True)
st.sidebar.header("3. Curseurs d'Optimisation")
with st.sidebar.expander("📈 Groupe A : Indicateurs & Canaux", expanded=False):
    ema_fast = st.slider("EMA Rapide", 2, 20, key="cfg_ema_f")
    ema_slow = st.slider("EMA Lente", 8, 60, key="cfg_ema_s")
    rsi_len = st.slider("Periode RSI", 5, 30, 14)
    atr_len = st.slider("Periode ATR", 7, 30, 14)
    bb_len = st.slider("Periode Bollinger", 10, 50, 20)
    bb_std = st.slider("Ecart-type Bollinger", 1.5, 3.0, 2.0, 0.1)
    sensibilite_swing = st.slider("Sensibilite Creux / Sommets", 1, 10, 5)
    periode_reg = st.slider("Periode Regression", 30, 1000, 100)

with st.sidebar.expander("🧬 Groupe B : ML RSI Lorentzian", expanded=False):
    ml_rsi_len = st.slider("Base RSI Length (ML)", 5, 30, 14)
    ml_k = st.slider("Voisins k (Analog Count)", 3, 25, 8)
    ml_mem = st.slider("Memoire ML (bars)", 150, 1000, 500, step=50)
    st_mult = st.slider("Multiplicateur ML Supertrend", 0.8, 3.5, 1.5, 0.1)

with st.sidebar.expander("🧠 Groupe C : Cerveau IA & Risque", expanded=True):
    seuil_confiance = st.slider("Seuil de confiance (%)", 50, 85, key="cfg_seuil") / 100.0
    horizon = st.slider("Horizon (periodes)", 2, 12, key="cfg_h")
    mult_atr = st.slider("Amplitude Point Bas/Haut (xATR)", 0.8, 3.0, step=0.1, key="cfg_atr")
    mult_sl = st.slider("Stop-Loss (xATR)", 1.0, 4.0, step=0.1, key="cfg_sl")
    mult_tp = st.slider("Take-Profit (xATR)", 1.5, 6.0, step=0.1, key="cfg_tp")
    max_depth = st.slider("Profondeur Arbre XGBoost", 2, 6, key="cfg_depth")
    capital = st.number_input("Capital (€)", value=5000, step=500)
    risque_pct = st.slider("Risque base / trade (%)", 0.5, 5.0, 1.0, 0.5)
    frais_pct = st.number_input("Frais + TTF (%)", value=0.40) / 100.0

st.sidebar.header("4. Sauvegarde Top 3 (JSON)")
if os.path.exists("top3_reglages.json"):
    with open("top3_reglages.json", "r", encoding="utf-8") as f_top:
        st.sidebar.download_button("⬇️ Exporter Top 3 (JSON)", data=f_top.read(), file_name="top3_reglages.json", mime="application/json")
fichier_import = st.sidebar.file_uploader("⬆️ Importer Top 3 (JSON)", type=["json"])
if fichier_import is not None:
    with open("top3_reglages.json", "wb") as f_out:
        f_out.write(fichier_import.getvalue())
    st.sidebar.success("✅ Top 3 restauré !")

options_ia = {
    "TRAIN_MULTI_ACTIONS": opt_multi_train, "SORTIE_FRACTIONNEE": opt_fractionne,
    "MODE_EXTREMUMS": opt_extremums, "MULT_ATR": mult_atr, "MULT_SL": mult_sl, "MULT_TP": mult_tp,
    "EMA_FAST": ema_fast, "EMA_SLOW": ema_slow, "RSI_LEN": rsi_len, "ATR_LEN": atr_len,
    "BB_LEN": bb_len, "BB_STD": bb_std, "ST_MULT": st_mult, "MAX_DEPTH": max_depth, "PERIODE_REG": periode_reg,
    "USE_ML_RSI": opt_ml_rsi, "ML_RSI_LEN": ml_rsi_len, "ML_K": ml_k, "ML_MEM": ml_mem,
    "SWING_PIVOTS": opt_swing, "SENSIBILITE_SWING": sensibilite_swing,
    "CROISEMENT_2_12": opt_mm2_12, "MODE_PEA": opt_pea,
    "SQUEEZE_BOLLINGER": opt_squeeze, "FILTRE_CAC40": opt_cac,
}

tab1, tab2, tab3, tab4 = st.tabs(["📈 Analyse & Mini-WarrenAI", "🔍 Scanner & Radar IA", "💼 Portefeuille PEA Global", "📒 Journal Réel"])
with tab1:
    col_s1, col_s2, col_s3 = st.columns([2, 1, 2])
    with col_s1:
        choix_sbf = st.selectbox("Action SBF 120 :", SBF_120, key="ticker_actif", format_func=lambda x: f"{x} - {NOMS_SBF120.get(x, x)}")
    with col_s2:
        ticker_libre = st.text_input("Ou autre ticker :", "")
    with col_s3:
        tf_labels = {"15 min": "15m", "1 heure": "1h", "4 heures": "4h", "1 jour": "1d", "1 semaine": "1wk", "1 mois": "1mo"}
        choix_tf = st.selectbox("Unite de temps :", list(tf_labels.keys()), index=3)
        intervalle_choisi = tf_labels[choix_tf]

    symbole = ticker_libre.strip().upper() if ticker_libre.strip() else choix_sbf
    cle_actif = f"{symbole}_{intervalle_choisi}"
    nom_complet = NOMS_SBF120.get(symbole, symbole)
    st.subheader(f"📊 {nom_complet} ({symbole}) — {choix_tf}")

    df_raw = charger_avec_cache(symbole, api_fmp, intervalle=intervalle_choisi)
    if df_raw is None or len(df_raw) < 30:
        st.error(f"Données insuffisantes pour {symbole} en {choix_tf}.")
        st.stop()

    top3_liste = charger_top3(cle_actif)
    c_opt1, c_opt2, c_opt3 = st.columns([2, 2, 2])
    with c_opt1:
        if st.button("🧠 Auto-Optimiser IA v4 (2 Passes & Top 3)"):
            with st.spinner("Exploration large + Raffinement fin..."):
                _, _, _, top3_liste, df_log = auto_optimiser_ia(df_raw, cle_actif, api_fmp, options=options_ia, frais_pct=frais_pct)
                st.session_state["df_log_opt"] = df_log
            if top3_liste:
                st.session_state["pending_cfg"] = top3_liste[0]
                st.rerun()
    with c_opt2:
        if top3_liste:
            choix_top = st.selectbox("🏆 Top 3 Réglages Mémorisés :", range(len(top3_liste)), format_func=lambda i: f"#{i+1} : {top3_liste[i]['label']}")
            if st.button("📥 Appliquer ce réglage Top 3"):
                st.session_state["pending_cfg"] = top3_liste[choix_top]
                st.rerun()
    with c_opt3:
        if st.button("💾 Enregistrer mes réglages manuels"):
            df_tmp, _, _ = executer_pipeline_ia(df_raw, api_fmp, horizon, seuil_confiance, options_ia)
            wf_t = df_tmp.dropna(subset=["proba_ia"]).copy()
            wf_t["ret_m"] = wf_t["close"].pct_change().fillna(0)
            wf_t["pos"] = wf_t["position_simulee"].shift(1).fillna(0)
            wf_t["ret_n"] = (wf_t["pos"] * wf_t["ret_m"]) - (wf_t["pos"].diff().abs().fillna(0) * (frais_pct / 2))
            p_m = float((1 + wf_t["ret_n"]).prod() - 1)
            tr_m = wf_t[wf_t["pos"] != 0]
            nb_m = int((wf_t["signal"] == 1).sum())
            wr_m = float((tr_m["ret_n"] > 0).mean()) if len(tr_m) > 0 else 0.0
            sc_m = (p_m * 100.0) + (wr_m * 45.0)
            sauvegarder_top3(cle_actif, [{"label": f"Perso WR {wr_m:.1%} | Perf {p_m:+.1%} | {nb_m} tr (H:{horizon}j)", "horizon": horizon, "seuil": seuil_confiance, "mult_atr": mult_atr, "mult_sl": mult_sl, "mult_tp": mult_tp, "ema_f": ema_fast, "ema_s": ema_slow, "max_depth": max_depth, "win_rate": round(wr_m*100, 1), "perf": round(p_m*100, 2), "score": round(sc_m, 2)}])
            st.success("✅ Tes réglages manuels ont été enregistrés dans le Top 3 !")

    if "df_log_opt" in st.session_state and not st.session_state["df_log_opt"].empty:
        with st.expander("📋 Journal d'auto-amélioration v4", expanded=False):
            st.dataframe(st.session_state["df_log_opt"], use_container_width=True)

    df, proba_actuelle, cac_haussier = executer_pipeline_ia(df_raw, api_fmp, horizon, seuil_confiance, options_ia)
    avis_brokers = recuperer_avis_brokers(symbole, api_fmp)
    dernier = df.iloc[-1]
    dist_sl = mult_sl * dernier["ATR"]
    sl, tp = dernier["close"] - dist_sl, dernier["close"] + (mult_tp * dernier["ATR"])

    facteur_kelly = min(2.0, max(0.5, (proba_actuelle / max(0.5, seuil_confiance)) ** 2)) if opt_kelly else 1.0
    risque_effectif = risque_pct * facteur_kelly
    nb_actions = int((capital * (risque_effectif / 100.0)) // dist_sl) if dist_sl > 0 else 0
    proba_vente_now = float(dernier.get("proba_vente", 0.0))
    ratio_rr = round(mult_tp / max(0.1, mult_sl), 2)

    alerte_res, msg_res = verifier_prochains_resultats(symbole) if opt_earnings else (False, "")
    if alerte_res:
        st.error(f"🛡️ **ALERTE CALENDRIER FINANCIER :** {msg_res} sur **{nom_complet}**. Risque élevé de gap à l'ouverture !")

    feux_verts = []
    if proba_actuelle >= seuil_confiance:
        feux_verts.append(f"Proba Point Bas {proba_actuelle:.0%}")
    if dernier.get("ML_BIAS", 0) == 1 and dernier.get("ML_CONF", 0) >= 50:
        feux_verts.append(f"ML RSI Haussier ({dernier.get('ML_CONF', 0):.0f}%)")
    if dernier.get("REG_ZSCORE", 0) <= -1.0 or dernier.get("SWING_BUY", 0) == 1:
        feux_verts.append("Zone Basse / Creux détecté")
    if top3_liste and top3_liste[0].get("win_rate", 0) > 55:
        feux_verts.append(f"Stratégie Top 3 ({top3_liste[0]['win_rate']}%)")

    if len(feux_verts) >= 2 and proba_actuelle >= seuil_confiance and not alerte_res:
        st.success(
            f"🎯 **PROPOSITION DE TRADE IA ({len(feux_verts)} Feux Verts : {', '.join(feux_verts)})**\n\n"
            f"* **Action :** Achat Point Bas sur **{nom_complet} ({symbole})** à **{dernier['close']:.2f} €**\n"
            f"* **Stop-Loss :** **{sl:.2f} €** ({(sl/dernier['close']-1)*100:.1f}%) | **Take-Profit :** **{tp:.2f} €** (+{(tp/dernier['close']-1)*100:.1f}%) | **Ratio Gain/Risque :** **{ratio_rr}x**\n"
            f"* **Taille PEA (Kelly {facteur_kelly:.1f}x) :** **{nb_actions} actions** (soit **{nb_actions * dernier['close']:.0f} €**, risque **{capital * risque_effectif / 100:.0f} €**)"
        )
    elif proba_vente_now >= seuil_confiance:
        st.warning(f"⚠️ **ALERTE PRISE DE PROFIT / POINT HAUT ({proba_vente_now:.0%}) :** L'IA détecte un sommet potentiel sur **{nom_complet}** autour de **{dernier['close']:.2f} €**.")

    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df["time"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="Cours", increasing_line_color="#26a69a", decreasing_line_color="#ef5350"))

    if not mode_epure:
        fig.add_trace(go.Scatter(x=df["time"], y=df["EMA_2"], mode="lines", name=f"EMA {ema_fast}", line=dict(color="#00E5FF", width=1.2)))
        fig.add_trace(go.Scatter(x=df["time"], y=df["EMA_12"], mode="lines", name=f"EMA {ema_slow}", line=dict(color="#FFD600", width=1.5)))
        if opt_ml_rsi and "ML_ST" in df.columns:
            fig.add_trace(go.Scatter(x=df["time"], y=df["ML_ST"], mode="lines", name="ML Supertrend", line=dict(color="#3b82f6", width=1.8)))
        if opt_reg:
            reg = calculer_regression_canaux(df, periode_reg)
            fig.add_trace(go.Scatter(x=reg["times"], y=reg["mid"], mode="lines", name="Regression", line=dict(color="#ffffff", width=1.5, dash="dash")))
            fig.add_trace(go.Scatter(x=reg["times"], y=reg["up1"], mode="lines", name="+1σ", line=dict(color="#ff9800", width=1, dash="dot")))
            fig.add_trace(go.Scatter(x=reg["times"], y=reg["up2"], mode="lines", name="+2σ", line=dict(color="#ef5350", width=1.5)))
            fig.add_trace(go.Scatter(x=reg["times"], y=reg["dn1"], mode="lines", name="-1σ", line=dict(color="#4caf50", width=1, dash="dot")))
            fig.add_trace(go.Scatter(x=reg["times"], y=reg["dn2"], mode="lines", name="-2σ", line=dict(color="#00e676", width=1.5)))
        if opt_swing and "SWING_BUY" in df.columns:
            creux, sommets = df[df["SWING_BUY"] == 1], df[df["SWING_SELL"] == 1]
            fig.add_trace(go.Scatter(x=creux["time"], y=creux["low"] * 0.97, mode="markers+text", name="CREUX", text=["CREUX"] * len(creux), textposition="bottom center", marker=dict(symbol="circle", size=10, color="#00E676")))
            fig.add_trace(go.Scatter(x=sommets["time"], y=sommets["high"] * 1.03, mode="markers+text", name="SOMMET", text=["SOMMET"] * len(sommets), textposition="top center", marker=dict(symbol="circle", size=10, color="#FF1744")))

    achats = df[df["signal"] == 1]
    ventes = df[df["signal"] == -1]
    fig.add_trace(go.Scatter(x=achats["time"], y=achats["low"] * 0.985, mode="markers+text", name="ACHAT IA", text=["ACHAT"] * len(achats), textposition="bottom center", marker=dict(symbol="triangle-up", size=14, color="#00e676", line=dict(color="#ffffff", width=1))))
    fig.add_trace(go.Scatter(x=ventes["time"], y=ventes["high"] * 1.015, mode="markers+text", name="VENTE IA", text=["VENTE"] * len(ventes), textposition="top center", marker=dict(symbol="triangle-down", size=14, color="#ff1744", line=dict(color="#ffffff", width=1))))
    axe_x = dict(type="category", nticks=15, tickangle=-45, tickfont=dict(color="#ffffff"), showgrid=True, gridcolor="#1f2937") if intervalle_choisi in ["15m", "1h", "4h"] else dict(type="date", dtick="M1" if intervalle_choisi == "1d" else "M3", tickformat="%b %Y", tickangle=-45, tickfont=dict(color="#ffffff"), showgrid=True, gridcolor="#1f2937")
    fig.update_layout(template="plotly_dark", paper_bgcolor="#131722", plot_bgcolor="#131722", font=dict(color="#ffffff", size=12), xaxis_rangeslider_visible=False, height=500, margin=dict(l=10, r=10, t=30, b=60), xaxis=axe_x, yaxis=dict(tickfont=dict(color="#ffffff"), showgrid=True, gridcolor="#1f2937"), legend=dict(font=dict(color="#ffffff")))
    st.plotly_chart(fig, use_container_width=True)

    if opt_ml_rsi and not mode_epure and "ML_RSI" in df.columns:
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=df["time"], y=df["ML_RSI"], mode="lines", name="ML RSI", line=dict(color="#38bdf8", width=2)))
        fig_rsi.add_trace(go.Scatter(x=df["time"], y=df["ML_RSI_SIG"], mode="lines", name="Signal SMA 14", line=dict(color="#e3b13a", width=1.5)))
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="#ef5350")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="#26a69a")
        fig_rsi.update_layout(template="plotly_dark", paper_bgcolor="#131722", plot_bgcolor="#131722", font=dict(color="#ffffff", size=11), height=220, margin=dict(l=10, r=10, t=20, b=40), xaxis=axe_x, yaxis=dict(range=[0, 100], tickfont=dict(color="#ffffff"), showgrid=True, gridcolor="#1f2937"), legend=dict(font=dict(color="#ffffff")))
        st.plotly_chart(fig_rsi, use_container_width=True)

    test_wf = df.dropna(subset=["proba_ia"]).copy()
    test_wf["ret_marche"] = test_wf["close"].pct_change().fillna(0)
    test_wf["position"] = test_wf["position_simulee"].shift(1).fillna(0)
    test_wf["ret_net"] = (test_wf["position"] * test_wf["ret_marche"]) - (test_wf["position"].diff().abs().fillna(0) * (frais_pct / 2))

    perf_ia = (1 + test_wf["ret_net"]).prod() - 1
    trades = test_wf[test_wf["position"] != 0]
    win_rate = (trades["ret_net"] > 0).mean() if len(trades) > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rendement Net Walk-Forward", f"{perf_ia:.2%}", f"Win Rate: {win_rate:.1%}")
    c2.metric("Proba IA Point Bas (Achat)", f"{proba_actuelle:.1%}", f"ML Conf: {dernier.get('ML_CONF', 0):.0f}%" if opt_ml_rsi else None)
    c3.metric("Proba IA Point Haut (Vente)", f"{proba_vente_now:.1%}", "Signal Sommet" if proba_vente_now >= seuil_confiance else "Neutre")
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

    importances = df.attrs.get("importances", {})
    if importances:
        with st.expander("🧠 Cerveau IA : Importance des 6 variables pures", expanded=False):
            df_imp = pd.DataFrame({"Indicateur": list(importances.keys()), "Poids (%)": [round(v * 100, 1) for v in importances.values()]}).sort_values("Poids (%)", ascending=True)
            fig_imp = go.Figure(go.Bar(x=df_imp["Poids (%)"], y=df_imp["Indicateur"], orientation="h", marker_color="#38bdf8"))
            fig_imp.update_layout(template="plotly_dark", paper_bgcolor="#131722", plot_bgcolor="#131722", font=dict(color="#ffffff", size=11), height=280, margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(fig_imp, use_container_width=True)

    if api_gemini:
        q_user = st.chat_input(f"Interroge Mini-WarrenAI sur {nom_complet}...")
        if q_user or st.session_state.auto_warren:
            question_finale = q_user if q_user else f"Fais-moi une analyse complète d'achat point bas / vente point haut sur {nom_complet} ({symbole}) en {choix_tf} avec les probabilités IA, le ML RSI Lorentzian, les avis brokers et SL/TP."
            st.session_state.auto_warren = False
            with st.chat_message("assistant"):
                with st.spinner(f"Analyse de {nom_complet} par Mini-WarrenAI..."):
                    try:
                        client = genai.Client(api_key=api_gemini.strip())
                        prompt = f"Analyse {nom_complet} ({symbole}, TF {choix_tf}) : Cours {dernier['close']:.2f}€, Proba Point Bas (Achat) {proba_actuelle:.1%}, Proba Point Haut (Vente) {proba_vente_now:.1%}, EMA {ema_fast}/{ema_slow} {dernier['EMA_2']:.2f}/{dernier['EMA_12']:.2f}, ML RSI {dernier.get('ML_RSI', 50):.1f} (Conf {dernier.get('ML_CONF', 0):.0f}%), {txt_brokers}, SL {sl:.2f}€, TP {tp:.2f}€. Question : {question_finale}"
                        rep = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
                        st.markdown(rep.text)
                    except Exception as e:
                        st.error(f"Détail Gemini : {e}")
with tab2:
    col_m1, col_m2 = st.columns([2, 1])
    with col_m1:
        mode_scan = st.radio("Périmètre du scan :", ["Top 20 CAC 40 (Rapide ~10s)", "Tout le SBF 120 (~45s)", "Liste personnalisée"], horizontal=True)
    with col_m2:
        seuil_pre_alerte = st.slider("Seuil Pré-Alerte Radar (%) :", 40, 65, 48) / 100.0

    if mode_scan == "Top 20 CAC 40 (Rapide ~10s)":
        tickers_scan = ["MC.PA", "TTE.PA", "AIR.PA", "SAN.PA", "OR.PA", "BNP.PA", "SU.PA", "AI.PA", "SAF.PA", "DG.PA", "CS.PA", "CAP.PA", "RMS.PA", "KER.PA", "ENGI.PA", "ACA.PA", "GLE.PA", "SGO.PA", "VIE.PA", "VK.PA"]
    elif mode_scan == "Tout le SBF 120 (~45s)":
        tickers_scan = SBF_120
    else:
        txt_perso = st.text_area("Tickers séparés par des virgules :", "VK.PA, MC.PA, TTE.PA, NVDA")
        tickers_scan = [t.strip().upper() for t in txt_perso.split(",") if t.strip()]

    col_sc1, col_sc2 = st.columns([1, 1])
    lancer_scan = col_sc1.button(f"🚀 Lancer le Scanner & Radar ({len(tickers_scan)} actions)")
    lancer_batch_opt = col_sc2.button(f"⚡ Auto-Optimiser Top 3 sur toute la liste ({len(tickers_scan)} actions)")

    if lancer_batch_opt:
        barre_b = st.progress(0)
        for i, t in enumerate(tickers_scan):
            df_t = charger_avec_cache(t, api_fmp)
            if df_t is not None and len(df_t) > 100:
                auto_optimiser_ia(df_t, f"{t}_1d", api_fmp, options=options_ia, frais_pct=frais_pct)
            barre_b.progress((i + 1) / len(tickers_scan))
        st.success("✅ Auto-optimisation groupée terminée ! Tous les Top 3 ont été mis à jour.")

    if lancer_scan:
        res_list, alertes_journal, propositions_radar = list(), list(), list()
        barre = st.progress(0)
        for i, t in enumerate(tickers_scan):
            df_t = charger_avec_cache(t, api_fmp)
            if df_t is not None and len(df_t) > 100:
                top3_t = charger_top3(f"{t}_1d")
                opt_t = options_ia.copy()
                if top3_t:
                    best_t = top3_t[0]
                    h_t, s_t, sl_m, tp_m = best_t["horizon"], best_t["seuil"], best_t["mult_sl"], best_t["mult_tp"]
                    opt_t.update({"MODE_EXTREMUMS": True, "MULT_ATR": best_t["mult_atr"], "MULT_SL": sl_m, "MULT_TP": tp_m, "EMA_FAST": best_t.get("ema_f", 2), "EMA_SLOW": best_t.get("ema_s", 12), "MAX_DEPTH": best_t.get("max_depth", 3)})
                    source_cfg = f"🏆 Top 3 ({best_t['win_rate']}%)"
                else:
                    h_t, s_t, sl_m, tp_m = horizon, seuil_confiance, mult_sl, mult_tp
                    source_cfg = "Curseurs"

                df_t, p_h, _ = executer_pipeline_ia(df_t, api_fmp, h_t, s_t, opt_t)
                d = df_t.iloc[-1]
                sl_t, tp_t = d["close"] - sl_m * d["ATR"], d["close"] + tp_m * d["ATR"]
                swing_txt = "🟢 CREUX" if d.get("SWING_BUY", 0) == 1 else ("🔴 SOMMET" if d.get("SWING_SELL", 0) == 1 else "-")
                res_list.append({
                    "Ticker": t, "Entreprise": NOMS_SBF120.get(t, t), "Reglage": source_cfg,
                    "Proba IA (%)": round(p_h * 100, 1), "ML RSI": round(d.get("ML_RSI", 50), 1),
                    "Pivot": swing_txt, "Cours": round(d["close"], 2),
                    "EMA": "🟢" if d["EMA_2"] > d["EMA_12"] else "🔴",
                    "SL": round(sl_t, 2), "TP": round(tp_t, 2)
                })
                if p_h >= seuil_pre_alerte:
                    nb_act_t = int((capital * (risque_pct / 100.0)) // max(0.01, sl_m * d["ATR"]))
                    type_sig = "FIRME" if p_h >= s_t else "PRE-ALERTE"
                    propositions_radar.append({
                        "Ticker": t, "Entreprise": NOMS_SBF120.get(t, t), "Proba": p_h, "Type": type_sig,
                        "Cours": d["close"], "SL": sl_t, "TP": tp_t, "RR": round(tp_m / max(0.1, sl_m), 2),
                        "Actions": nb_act_t, "Source": source_cfg
                    })
                if p_h >= s_t:
                    alertes_journal.append({"Ticker": t, "Prix": d["close"], "SL": sl_t, "TP": tp_t, "Proba": p_h})
            barre.progress((i + 1) / len(tickers_scan))
        if res_list:
            st.session_state.df_scan_res = pd.DataFrame(res_list).sort_values(by=["Proba IA (%)"], ascending=False).reset_index(drop=True)
            st.session_state.propositions_radar = propositions_radar
            if opt_journal and alertes_journal:
                mettre_a_jour_journal(api_fmp, alertes_journal)
    if "propositions_radar" in st.session_state and st.session_state.propositions_radar:
        st.markdown("### 🎯 Radar d'Opportunités & Pré-Alertes IA")
        for prop in st.session_state.propositions_radar:
            msg_radar = (
                f"**[{prop['Type']}] {prop['Entreprise']} ({prop['Ticker']})** — Confiance IA : **{prop['Proba']:.1%}** ({prop['Source']}) | "
                f"Entrée : **{prop['Cours']:.2f} €** | SL : **{prop['SL']:.2f} €** | TP : **{prop['TP']:.2f} €** (R/R : **{prop['RR']}x**) | "
                f"Position PEA : **{prop['Actions']} actions** ({prop['Actions'] * prop['Cours']:.0f} €)"
            )
            if prop["Type"] == "FIRME":
                st.success(msg_radar)
            else:
                st.warning(msg_radar)

    if "df_scan_res" in st.session_state and not st.session_state.df_scan_res.empty:
        st.info("👆 Clique sur la case à gauche d'une ligne pour ouvrir son graphique et ses réglages dans le 1er onglet.")
        selection = st.dataframe(st.session_state.df_scan_res, use_container_width=True, on_select="rerun", selection_mode="single-row")
        if selection and len(selection.selection.rows) > 0:
            ligne_idx = selection.selection.rows[0]
            ticker_choisi = st.session_state.df_scan_res.iloc[ligne_idx]["Ticker"]
            nom_choisi = st.session_state.df_scan_res.iloc[ligne_idx]["Entreprise"]
            if st.session_state.ticker_actif != ticker_choisi:
                st.session_state["pending_ticker"] = ticker_choisi
                st.session_state.auto_warren = True
                top3_clic = charger_top3(f"{ticker_choisi}_1d")
                if top3_clic:
                    st.session_state["pending_cfg"] = top3_clic[0]
                st.rerun()
            st.success(f"✅ {nom_choisi} ({ticker_choisi}) chargé ! Cliquez sur l'onglet '📈 Analyse & Mini-WarrenAI' en haut à gauche.")

with tab3:
    st.subheader("💼 Simulateur de Portefeuille PEA Global (Rotation sur les meilleurs signaux)")
    col_p1, col_p2 = st.columns([1, 2])
    max_lignes = col_p1.slider("Nombre max de lignes simultanées en PEA :", 2, 6, 3)
    tickers_pf = ["MC.PA", "TTE.PA", "AIR.PA", "SAN.PA", "OR.PA", "BNP.PA", "SU.PA", "AI.PA", "SAF.PA", "CS.PA", "CAP.PA", "SGO.PA", "VK.PA", "GLE.PA", "DG.PA"]
    if col_p2.button("🚀 Simuler mon Portefeuille PEA sur 1 an (Top 15 CAC 40)"):
        with st.spinner("Simulation de rotation du capital réel sur les meilleurs signaux Top 3..."):
            df_cap, bilan = simuler_portefeuille_global(tickers_pf, api_fmp, capital_init=float(capital), max_lignes=max_lignes, frais_pct=frais_pct, options_base=options_ia)
            st.session_state["bilan_pf"] = (df_cap, bilan)

    if "bilan_pf" in st.session_state:
        df_cap, bilan = st.session_state["bilan_pf"]
        if not df_cap.empty:
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Capital Initial", f"{capital:,.0f} €")
            p2.metric("Capital Final PEA", f"{bilan['capital_final']:,.0f} €", f"{bilan['perf']:+.2%}")
            p3.metric("Trades Exécutés", bilan["nb_trades"])
            p4.metric("Win Rate Global", f"{bilan['win_rate']:.1%}")

            fig_pf = go.Figure(go.Scatter(x=df_cap["Date"], y=df_cap["Capital_PEA"], mode="lines", name="Capital PEA (€)", line=dict(color="#00e676", width=2.5), fill="tozeroy", fillcolor="rgba(0, 230, 118, 0.1)"))
            fig_pf.update_layout(template="plotly_dark", paper_bgcolor="#131722", plot_bgcolor="#131722", font=dict(color="#ffffff"), height=380, margin=dict(l=10, r=10, t=20, b=30))
            st.plotly_chart(fig_pf, use_container_width=True)

            if "journal" in bilan and not bilan["journal"].empty:
                with st.expander("📋 Détail des trades simulés du portefeuille global"):
                    st.dataframe(bilan["journal"], use_container_width=True)

with tab4:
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
