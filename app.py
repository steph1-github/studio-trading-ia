import os
from google import genai
from moteur_ia import JOURNAL_FILE, charger_avec_cache, executer_pipeline_ia, mettre_a_jour_journal
import pandas as pd
import streamlit as st
from streamlit_lightweight_charts import renderLightweightCharts

st.set_page_config(layout="wide", page_title="Studio Trading IA Modulaire")
st.markdown(
    "<style>.stApp { background-color: #131722; color: #ffffff; }"
    " [data-testid='stMetricValue'] { color: #ffffff !important; }"
    " [data-testid='stMetricLabel'] { color: #9ca3af !important; }</style>",
    unsafe_allow_html=True,
)

default_fmp = st.secrets.get("API_FMP", "") if hasattr(st, "secrets") else ""
default_gemini = (
    st.secrets.get("API_GEMINI", "") if hasattr(st, "secrets") else ""
)

st.sidebar.header("1. Cles API")
api_fmp = st.sidebar.text_input("Cle API FMP", value=default_fmp, type="password")
api_gemini = st.sidebar.text_input(
    "Cle API Gemini", value=default_gemini, type="password"
)

st.sidebar.header("2. Laboratoire IA (ON / OFF)")
opt_triple = st.sidebar.toggle(
    "Triple Barrier (TP avant SL)",
    value=True,
    help="Entraîne XGBoost à viser le Take-Profit avant le Stop-Loss",
)
opt_cac = st.sidebar.toggle(
    "Filtre & Force Relative France (EWQ)",
    value=True,
    help="Bloque les achats si le marché français est sous sa MM200",
)
opt_meta = st.sidebar.toggle(
    "Meta-Labeling (Double filtre)",
    value=False,
    help="Exige un signal technique primaire avant validation IA",
)
opt_journal = st.sidebar.toggle(
    "Journal de suivi reel (CSV)",
    value=True,
    help="Suit la réussite réelle des signaux passés",
)

options_ia = {
    "TRIPLE_BARRIER": opt_triple,
    "FILTRE_CAC40": opt_cac,
    "META_LABELING": opt_meta,
}

st.sidebar.header("3. Reglages & Risque")
seuil_confiance = st.sidebar.slider("Seuil de confiance (%)", 50, 85, 62) / 100.0
horizon = st.sidebar.slider("Horizon (jours)", 2, 10, 5)
capital = st.sidebar.number_input("Capital (€)", value=5000, step=500)
risque_pct = st.sidebar.slider("Risque max / trade (%)", 0.5, 5.0, 1.0, 0.5)
frais_pct = st.sidebar.number_input("Frais + TTF (%)", value=0.40) / 100.0

if not api_fmp:
  st.warning(
      "👈 Entre ta cle API gratuite Financial Modeling Prep dans le menu de"
      " gauche."
  )
  st.stop()

tab1, tab2, tab3 = st.tabs([
    "📈 Analyse & Mini-WarrenAI",
    "🔍 Scanner CAC 40",
    "📒 Journal de Performance Reelle",
])

with tab1:
  symbole = st.text_input(
      "Ticker (ex: MC.PA, TTE.PA, AIR.PA, SAN.PA, AAPL)", "MC.PA"
  ).upper()
  df_raw = charger_avec_cache(symbole, api_fmp)

  if df_raw is None:
    st.error(
        f"Ticker {symbole} introuvable ou quota API atteint. Vérifie le"
        " symbole (ex: MC.PA)."
    )
    st.stop()

  df, proba_actuelle, cac_haussier = executer_pipeline_ia(
      df_raw, api_fmp, horizon, seuil_confiance, options_ia
  )

  if opt_cac and not cac_haussier:
    st.warning(
        "🛡️ FILTRE MARCHÉ FRANÇAIS ACTIF : L'indice France (EWQ) est en tendance"
        " baissière (< MM200). Les signaux d'achat sont temporairement"
        " suspendus."
    )

  candles = df[["time", "open", "high", "low", "close"]].to_dict("records")
  markers = []
  for i in range(1, len(df)):
    if df["signal"].iloc[i] == 1 and df["signal"].iloc[i - 1] != 1:
      markers.append({
          "time": df["time"].iloc[i],
          "position": "belowBar",
          "color": "#26a69a",
          "shape": "arrowUp",
          "text": "BUY",
      })
    elif df["signal"].iloc[i] == -1 and df["signal"].iloc[i - 1] != -1:
      markers.append({
          "time": df["time"].iloc[i],
          "position": "aboveBar",
          "color": "#ef5350",
          "shape": "arrowDown",
          "text": "SELL",
      })

  series = [
      {
          "type": "Candlestick",
          "data": candles,
          "options": {
              "upColor": "#26a69a",
              "downColor": "#ef5350",
              "borderVisible": False,
              "wickUpColor": "#26a69a",
              "wickDownColor": "#ef5350",
          },
          "markers": markers,
      },
      {
          "type": "Line",
          "data": (
              df[["time", "EMA_20"]]
              .dropna()
              .rename(columns={"EMA_20": "value"})
              .to_dict("records")
          ),
          "options": {"color": "#2962FF", "lineWidth": 2},
      },
  ]
  renderLightweightCharts(
      [{
          "chart": {
              "layout": {
                  "textColor": "#d1d4dc",
                  "background": {"type": "solid", "color": "#131722"},
              },
              "height": 450,
          },
          "series": series,
      }],
      "chart_modulaire",
  )

  test_wf = df.dropna(subset=["proba_ia"]).copy()
  test_wf["ret_marche"] = test_wf["close"].pct_change().fillna(0)
  test_wf["position"] = test_wf["signal"].shift(1).fillna(0)
  test_wf["ret_net"] = (test_wf["position"] * test_wf["ret_marche"]) - (
      test_wf["position"].diff().abs().fillna(0) * (frais_pct / 2)
  )

  perf_ia = (1 + test_wf["ret_net"]).prod() - 1
  trades = test_wf[test_wf["position"] != 0]
  win_rate = (trades["ret_net"] > 0).mean() if len(trades) > 0 else 0

  dernier = df.iloc[-1]
  dist_sl = 2 * dernier["ATR"]
  sl, tp = dernier["close"] - dist_sl, dernier["close"] + (3 * dernier["ATR"])
  nb_actions = (
      int((capital * (risque_pct / 100.0)) // dist_sl) if dist_sl > 0 else 0
  )

  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Rendement Net Walk-Forward", f"{perf_ia:.2%}")
  c2.metric("Win Rate Net", f"{win_rate:.1%}")
  c3.metric("Proba IA Aujourd'hui", f"{proba_actuelle:.1%}")
  c4.metric(
      "Position PEA Conseillée",
      f"{nb_actions} actions ({nb_actions * dernier['close']:.0f} €)",
      f"SL: {sl:.2f} | TP: {tp:.2f}",
  )

  if api_gemini:
    q_user = st.chat_input(f"Interroge Mini-WarrenAI sur {symbole}...")
    if q_user:
      with st.chat_message("assistant"):
        with st.spinner("Analyse en cours..."):
          client = genai.Client(api_key=api_gemini)
          prompt = (
              f"Analyse quantitativement {symbole} (Cours: {dernier['close']:.2f},"
              f" RSI: {dernier['RSI']:.1f}, Proba IA: {proba_actuelle:.1%}, Perf"
              f" Backtest Net: {perf_ia:.2%}, Marché France haussier:"
              f" {cac_haussier}, SL: {sl:.2f}, TP: {tp:.2f}). Question :"
              f" {q_user}"
          )
          rep = client.models.generate_content(
              model="gemini-2.5-flash", contents=prompt
          )
          st.markdown(rep.text)

with tab2:
  liste_tickers = st.text_area(
      "Tickers à scanner :",
      "MC.PA, TTE.PA, AIR.PA, SAN.PA, OR.PA, BNP.PA, SU.PA, AI.PA, SAF.PA,"
      " DG.PA",
  )
  if st.button("🚀 Lancer le Scanner avec les options actives"):
    tickers = [t.strip().upper() for t in liste_tickers.split(",") if t.strip()]
    res_list, alertes_journal = [], []
    barre = st.progress(0)
    for i, t in enumerate(tickers):
      df_t = charger_avec_cache(t, api_fmp)
      if df_t is not None and len(df_t) > 100:
        df_t, p_h, _ = executer_pipeline_ia(
            df_t, api_fmp, horizon, seuil_confiance, options_ia
        )
        d = df_t.iloc[-1]
        sl_t, tp_t = d["close"] - 2 * d["ATR"], d["close"] + 3 * d["ATR"]
        res_list.append({
            "Ticker": t,
            "Proba IA (%)": round(p_h * 100, 1),
            "Cours": round(d["close"], 2),
            "SL": round(sl_t, 2),
            "TP": round(tp_t, 2),
        })
        if p_h >= seuil_confiance:
          alertes_journal.append({
              "Ticker": t,
              "Prix": d["close"],
              "SL": sl_t,
              "TP": tp_t,
              "Proba": p_h,
          })
      barre.progress((i + 1) / len(tickers))

    if res_list:
      st.dataframe(
          pd.DataFrame(res_list).sort_values(
              by="Proba IA (%)", ascending=False
          ),
          use_container_width=True,
      )
      if opt_journal and alertes_journal:
        mettre_a_jour_journal(api_fmp, alertes_journal)
        st.success(
            f"📒 {len(alertes_journal)} alerte(s) enregistrée(s) dans le"
            " Journal de suivi !"
        )

with tab3:
  st.subheader("📒 Suivi Réel des Alertes IA (Feedback Loop)")
  if opt_journal:
    if st.button("🔄 Actualiser les résultats (Vérifier SL / TP touchés)"):
      df_journal = mettre_a_jour_journal(api_fmp)
    elif os.path.exists(JOURNAL_FILE):
      df_journal = pd.read_csv(JOURNAL_FILE)
    else:
      df_journal = pd.DataFrame()

    if not df_journal.empty:
      clos = df_journal[df_journal["Statut"] != "EN COURS"]
      taux_reussite = (
          (clos["Statut"] == "GAGNE (TP)").mean() if len(clos) > 0 else 0
      )
      j1, j2, j3 = st.columns(3)
      j1.metric("Total Alertes Emises", len(df_journal))
      j2.metric("Trades Clotures", len(clos))
      j3.metric("Taux de Reussite Reel", f"{taux_reussite:.1%}")
      st.dataframe(df_journal, use_container_width=True)
    else:
      st.info(
          "Aucune alerte enregistrée pour le moment. Lance un scan pour"
          " alimenter le journal."
      )
  else:
    st.warning(
        "Active l'option 'Journal de suivi reel (CSV)' dans le menu de gauche."
    )
