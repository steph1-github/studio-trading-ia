import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from google import genai
from moteur_ia import charger_avec_cache, executer_pipeline_ia, mettre_a_jour_journal, JOURNAL_FILE

st.set_page_config(layout="wide", page_title="Studio Trading IA SBF 120")
st.markdown(
    "<style>.stApp { background-color: #131722; color: #ffffff; }"
    " [data-testid='stMain'] p, [data-testid='stMain'] li, [data-testid='stMain'] span, [data-testid='stMain'] div { color: #ffffff !important; }"
    " [data-testid='stSidebar'] p, [data-testid='stSidebar'] span, [data-testid='stSidebar'] label, [data-testid='stSidebar'] h2 { color: #111827 !important; }"
    " [data-testid='stMetricLabel'] { color: #9ca3af !important; }"
    " [data-testid='stAlert'] { background-color: #1e293b !important; border: 1px solid #38bdf8 !important; }"
    " textarea, input, select { color: #111827 !important; }</style>",
    unsafe_allow_html=True,
)

SBF_120 = [
    "AC.PA", "ACA.PA", "AF.PA", "AI.PA", "AIR.PA", "ALD.PA", "ALO.PA", "AM.PA", "AMUN.PA", "APAM.PA",
    "ARG.PA", "ATE.PA", "ATO.PA", "AKE.PA", "BVI.PA", "BB.PA", "BEN.PA", "BIM.PA", "BNP.PA", "BOL.PA",
    "CA.PA", "CAP.PA", "CARM.PA", "CO.PA", "COFA.PA", "COV.PA", "CS.PA", "DBG.PA", "DEC.PA", "DG.PA",
    "DSY.PA", "EDEN.PA", "EL.PA", "ELIOR.PA", "ELIS.PA", "EN.PA", "ENGI.PA", "ERA.PA", "ERF.PA", "ETL.PA",
    "EUR.PA", "FDJ.PA", "FGR.PA", "FNAC.PA", "FR.PA", "FRVIA.PA", "GFC.PA", "GET.PA", "GLE.PA", "GTT.PA",
    "HO.PA", "ICAD.PA", "IDP.PA", "ILD.PA", "IMB.PA", "INF.PA", "IPN.PA", "IPS.PA", "JCQ.PA", "KER.PA",
    "LI.PA", "LR.PA", "LSS.PA", "MC.PA", "MDM.PA", "MF.PA", "MGIC.PA", "ML.PA", "MMT.PA", "MRN.PA",
    "MT.AS", "NEX.PA", "NK.PA", "NXI.PA", "OPM.PA", "OR.PA", "ORA.PA", "ORP.PA", "PARP.PA", "PEUG.PA",
    "PHARM.PA", "PLX.PA", "POM.PA", "PUB.PA", "RCO.PA", "RNO.PA", "RI.PA", "RMS.PA", "RUI.PA", "RXL.PA",
    "SAF.PA", "SAN.PA", "SBT.PA", "SCR.PA", "SDG.PA", "SEB.PA", "SESG.PA", "SGO.PA", "SK.PA", "SOI.PA",
    "SOP.PA", "SPIE.PA", "STLAP.PA", "STMPA.PA", "SU.PA", "SW.PA", "TE.PA", "TEP.PA", "TFI.PA", "TRI.PA",
    "TTE.PA", "UBI.PA", "URW.PA", "VCT.PA", "VIE.PA", "VIRP.PA", "VIV.PA", "VK.PA", "VRLA.PA", "WLN.PA"
]

default_fmp = st.secrets.get("API_FMP", "") if hasattr(st, "secrets") else ""
default_gemini = st.secrets.get("API_GEMINI", "") if hasattr(st, "secrets") else ""

st.sidebar.header("1. Cles API")
api_fmp = st.sidebar.text_input("Cle API FMP", value=default_fmp, type="password")
api_gemini = st.sidebar.text_input("Cle API Gemini", value=default_gemini, type="password")

st.sidebar.header("2. Laboratoire IA (ON / OFF)")
opt_swing = st.sidebar.toggle("Detecteur Sommets / Creux (Swing)", value=True)
sensibilite_swing = st.sidebar.slider("Sensibilite Creux / Sommets", 1, 10, 5, help="1 = Grands cycles majeurs | 10 = Petits retournements rapides")
opt_mm2_12 = st.sidebar.toggle("Filtre Moyennes 2j / 12j", value=True)
opt_pea = st.sidebar.toggle("Mode PEA (Achat seul, sans Short)", value=True)
opt_squeeze = st.sidebar.toggle("Detecteur Squeeze / Breakout", value=True)
opt_triple = st.sidebar.toggle("Triple Barrier (TP avant SL)", value=True)
opt_cac = st.sidebar.toggle("Filtre & Force Relative CAC 40", value=True)
opt_meta = st.sidebar.toggle("Meta-Labeling (Double filtre)", value=False)
opt_journal = st.sidebar.toggle("Journal de suivi reel (CSV)", value=True)

options_ia = {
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
    col_s1, col_s2 = st.columns([2, 1])
    with col_s1:
        choix_sbf = st.selectbox("Choisir dans le SBF 120 :", SBF_120, index=SBF_120.index("VK.PA"))
    with col_s2:
        ticker_libre = st.text_input("Ou taper un autre ticker (ex: NVDA) :", "")
    symbole = ticker_libre.strip().upper() if ticker_libre.strip() else choix_sbf

    df_raw = charger_avec_cache(symbole, api_fmp)
    if df_raw is None:
        st.error(f"Ticker {symbole} introuvable.")
        st.stop()

    df, proba_actuelle, cac_haussier = executer_pipeline_ia(df_raw, api_fmp, horizon, seuil_confiance, options_ia)

    if opt_cac and not cac_haussier:
        st.warning("🛡️ FILTRE CAC 40 ACTIF : L'indice ^FCHI est sous sa MM200. Achats IA stricts suspendus.")

    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df["time"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="Cours", increasing_line_color="#26a69a", decreasing_line_color="#ef5350"))
    fig.add_trace(go.Scatter(x=df["time"], y=df["EMA_2"], mode="lines", name="EMA 2j", line=dict(color="#00E5FF", width=1.2)))
    fig.add_trace(go.Scatter(x=df["time"], y=df["EMA_12"], mode="lines", name="EMA 12j", line=dict(color="#FFD600", width=1.5)))
    fig.add_trace(go.Scatter(x=df["time"], y=df["EMA_20"], mode="lines", name="EMA 20j", line=dict(color="#2962FF", width=1.5, dash="dot")))

    achats = df[df["signal"] == 1]
    ventes = df[df["signal"] == -1]
    fig.add_trace(go.Scatter(x=achats["time"], y=achats["low"] * 0.985, mode="markers+text", name="IA BUY", text=["BUY"] * len(achats), textposition="bottom center", marker=dict(symbol="triangle-up", size=12, color="#26a69a")))
    fig.add_trace(go.Scatter(x=ventes["time"], y=ventes["high"] * 1.015, mode="markers+text", name="IA SELL", text=["SELL"] * len(ventes), textposition="top center", marker=dict(symbol="triangle-down", size=12, color="#ef5350")))

    if opt_swing and "SWING_BUY" in df.columns:
        creux = df[df["SWING_BUY"] == 1]
        sommets = df[df["SWING_SELL"] == 1]
        fig.add_trace(go.Scatter(x=creux["time"], y=creux["low"] * 0.97, mode="markers+text", name="CREUX", text=["CREUX"] * len(creux), textposition="bottom center", marker=dict(symbol="circle", size=11, color="#00E676", line=dict(color="#ffffff", width=1.5))))
        fig.add_trace(go.Scatter(x=sommets["time"], y=sommets["high"] * 1.03, mode="markers+text", name="SOMMET", text=["SOMMET"] * len(sommets), textposition="top center", marker=dict(symbol="circle", size=11, color="#FF1744", line=dict(color="#ffffff", width=1.5))))

    fig.update_layout(template="plotly_dark", paper_bgcolor="#131722", plot_bgcolor="#131722", xaxis_rangeslider_visible=False, height=500, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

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
    c3.metric("Proba IA Aujourd'hui", f"{proba_actuelle:.1%}")
    c4.metric("Position PEA Conseillée", f"{nb_actions} actions ({nb_actions * dernier['close']:.0f} €)", f"SL: {sl:.2f} | TP: {tp:.2f}")

    if api_gemini:
        q_user = st.chat_input(f"Interroge Mini-WarrenAI sur {symbole}...")
        if q_user:
            with st.chat_message("assistant"):
                with st.spinner("Analyse en cours..."):
                    try:
                        client = genai.Client(api_key=api_gemini.strip())
                        prompt = f"Analyse {symbole} (Cours: {dernier['close']:.2f}, EMA2/12: {dernier['EMA_2']:.2f}/{dernier['EMA_12']:.2f}, RSI: {dernier['RSI']:.1f}, Proba IA: {proba_actuelle:.1%}, Creux: {dernier.get('SWING_BUY', 0)}, Sommet: {dernier.get('SWING_SELL', 0)}, Perf Net: {perf_ia:.2%}, SL: {sl:.2f}, TP: {tp:.2f}). Question : {q_user}"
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
                res_list.append({"Ticker": t, "Proba IA (%)": round(p_h * 100, 1), "Pivot": swing_txt, "Cours": round(d["close"], 2), "EMA 2/12": "🟢" if d["EMA_2"] > d["EMA_12"] else "🔴", "SL": round(sl_t, 2), "TP": round(tp_t, 2)})
                if p_h >= seuil_confiance or (opt_swing and d.get("SWING_BUY", 0) == 1):
                    alertes_journal.append({"Ticker": t, "Prix": d["close"], "SL": sl_t, "TP": tp_t, "Proba": p_h})
            barre.progress((i + 1) / len(tickers_scan))

        if res_list:
            df_res = pd.DataFrame(res_list).sort_values(by=["Pivot", "Proba IA (%)"], ascending=[False, False])
            st.dataframe(df_res, use_container_width=True)
            if opt_journal and alertes_journal:
                mettre_a_jour_journal(api_fmp, alertes_journal)
                st.success(f"📒 {len(alertes_journal)} opportunité(s) enregistrée(s) dans le Journal !")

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
