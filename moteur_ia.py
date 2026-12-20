from datetime import datetime
import os
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import pandas_ta as ta
import requests
from xgboost import XGBClassifier

CACHE_DIR = "cache_donnees"
JOURNAL_FILE = "historique_alertes.csv"
os.makedirs(CACHE_DIR, exist_ok=True)

def date_paris():
  return datetime.now(ZoneInfo("Europe/Paris")).strftime("%Y-%m-%d")

def charger_avec_cache(symbol, api_fmp=""):
  fichier_cache = os.path.join(
      CACHE_DIR, f"{symbol.replace('^', 'IND_')}.parquet"
  )
  aujourdhui = date_paris()

  if os.path.exists(fichier_cache):
    df_cache = pd.read_parquet(fichier_cache)
    if (
        len(df_cache) > 0
        and str(df_cache["time"].iloc[-1])[:10] == aujourdhui
    ):
      return df_cache

  # Récupération directe fiable (Actions France .PA, Europe, US et Indices ^FCHI) sans limite de clé API
  domaine = "query1.finance" + ".yahoo.com"
  url = f"https://{domaine}/v8/finance/chart/{symbol}"
  headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
  try:
    resp = requests.get(
        url,
        params={"range": "2y", "interval": "1d"},
        headers=headers,
        timeout=15,
    ).json()
    result = resp["chart"]["result"][0]
    timestamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]

    df = pd.DataFrame({
        "time": pd.to_datetime(timestamps, unit="s").strftime("%Y-%m-%d"),
        "open": quote["open"],
        "high": quote["high"],
        "low": quote["low"],
        "close": quote["close"],
        "volume": quote["volume"],
    })
    df = (
        df.dropna(subset=["close"])
        .drop_duplicates(subset=["time"])
        .reset_index(drop=True)
    )
    if len(df) > 0:
      df.to_parquet(fichier_cache, index=False)
      return df
  except Exception:
    return None

  return None

def calculer_triple_barrier(df, horizon, mult_tp=3.0, mult_sl=2.0):
  targets = np.zeros(len(df))
  closes, highs, lows, atrs = (
      df["close"].values,
      df["high"].values,
      df["low"].values,
      df["ATR"].values,
  )

  for i in range(len(df) - horizon):
    if np.isnan(atrs[i]) or atrs[i] == 0:
      continue
    tp = closes[i] + (mult_tp * atrs[i])
    sl = closes[i] - (mult_sl * atrs[i])
    for j in range(1, horizon + 1):
      if lows[i + j] <= sl:
        targets[i] = 0
        break
      if highs[i + j] >= tp:
        targets[i] = 1
        break
  return targets

def executer_pipeline_ia(
    df_raw, api_fmp="", horizon=5, seuil=0.62, options=None
):
  if options is None:
    options = {
        "TRIPLE_BARRIER": True,
        "FILTRE_CAC40": True,
        "META_LABELING": False,
    }

  df = df_raw.copy()
  df["EMA_20"] = ta.ema(df["close"], length=20)
  df["EMA_50"] = ta.ema(df["close"], length=50)
  df["RSI"] = ta.rsi(df["close"], length=14)
  df["ATR"] = ta.atr(df["high"], df["low"], df["close"], length=14)

  macd = ta.macd(df["close"])
  df["MACD_HIST"] = macd.iloc[:, 1] if macd is not None else 0.0

  df["DIST_EMA20"] = (df["close"] - df["EMA_20"]) / df["EMA_20"].replace(
      0, np.nan
  )
  df["MOMENTUM"] = df["close"].pct_change(5)
  vol_mean = df["volume"].rolling(20).mean().replace(0, np.nan)
  df["VOL_RATIO"] = (df["volume"] / vol_mean).fillna(1.0)

  features = ["RSI", "MACD_HIST", "DIST_EMA20", "MOMENTUM", "VOL_RATIO"]

  # Filtre & Force Relative sur le vrai indice CAC 40 (^FCHI)
  cac_haussier = True
  if options.get("FILTRE_CAC40"):
    df_cac = charger_avec_cache("^FCHI", api_fmp)
    if df_cac is not None and len(df_cac) > 200:
      df_cac["CAC_MM200"] = ta.ema(df_cac["close"], length=200)
      df_cac["CAC_MOM"] = df_cac["close"].pct_change(5).fillna(0)
      df_cac["CAC_REGIME"] = (df_cac["close"] > df_cac["CAC_MM200"]).astype(
          int
      )
      df = pd.merge(
          df,
          df_cac[["time", "CAC_MOM", "CAC_REGIME"]],
          on="time",
          how="left",
      )
      df["CAC_MOM"] = df["CAC_MOM"].ffill().fillna(0)
      df["CAC_REGIME"] = df["CAC_REGIME"].ffill().fillna(1)
      df["FORCE_REL_CAC"] = df["MOMENTUM"] - df["CAC_MOM"]
      features.append("FORCE_REL_CAC")
      cac_haussier = bool(df["CAC_REGIME"].iloc[-1] == 1)

  if options.get("TRIPLE_BARRIER"):
    df["target"] = calculer_triple_barrier(df, horizon)
    df.iloc[-horizon:, df.columns.get_loc("target")] = np.nan
  else:
    df["futur_ret"] = df["close"].shift(-horizon) / df["close"] - 1
    df["target"] = np.where(
        df["futur_ret"].isna(), np.nan, (df["futur_ret"] > 0.005).astype(int)
    )

  if options.get("META_LABELING"):
    df["signal_primaire"] = (
        (df["close"] > df["EMA_20"]) & (df["RSI"] < 70)
    ).astype(int)
    features.append("signal_primaire")
  else:
    df["signal_primaire"] = 1

  df_clean = df.dropna(subset=features + ["target"]).copy()
  if len(df_clean) < 80 or df_clean["target"].nunique() < 2:
    df["proba_ia"] = np.nan
    df["signal"] = 0
    return df, 0.0, cac_haussier

  n = len(df_clean)
  start_train = int(n * 0.5)
  step = max(15, int((n - start_train) / 4))
  probas_wf = pd.Series(index=df_clean.index, dtype=float)

  for i in range(start_train, n, step):
    train_s = df_clean.iloc[:i]
    test_s = df_clean.iloc[i : min(i + step, n)]
    if len(test_s) == 0 or train_s["target"].nunique() < 2:
      continue
    m = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
        eval_metric="logloss",
    )
    m.fit(train_s[features], train_s["target"])
    probas_wf.loc[test_s.index] = m.predict_proba(test_s[features])[:, 1]

  model_final = XGBClassifier(
      n_estimators=100,
      max_depth=3,
      learning_rate=0.05,
      random_state=42,
      eval_metric="logloss",
  )
  model_final.fit(df_clean[features], df_clean["target"])
  derniere = df.dropna(subset=features).iloc[[-1]]
  proba_actuelle = float(model_final.predict_proba(derniere[features])[0, 1])

  df["proba_ia"] = probas_wf
  df["signal"] = 0

  cond_achat = (df["proba_ia"] >= seuil) & (df["signal_primaire"] == 1)
  if options.get("FILTRE_CAC40") and "CAC_REGIME" in df.columns:
    cond_achat = cond_achat & (df["CAC_REGIME"] == 1)

  df.loc[cond_achat, "signal"] = 1
  df.loc[df["proba_ia"] <= (1 - seuil), "signal"] = -1

  if options.get("FILTRE_CAC40") and not cac_haussier:
    proba_actuelle = min(proba_actuelle, 0.49)

  return df, proba_actuelle, cac_haussier

def mettre_a_jour_journal(api_fmp="", nouvelles_alertes=None):
  cols = [
      "Date",
      "Ticker",
      "Prix_Entree",
      "SL",
      "TP",
      "Proba_IA",
      "Statut",
      "Rendement_Pct",
  ]
  df_j = (
      pd.read_csv(JOURNAL_FILE)
      if os.path.exists(JOURNAL_FILE)
      else pd.DataFrame(columns=cols)
  )

  for idx, row in df_j[df_j["Statut"] == "EN COURS"].iterrows():
    df_hist = charger_avec_cache(row["Ticker"], api_fmp)
    if df_hist is None:
      continue
    apres = df_hist[df_hist["time"] > str(row["Date"])]
    for _, bougie in apres.iterrows():
      if bougie["low"] <= row["SL"]:
        df_j.at[idx, "Statut"] = "PERDU (SL)"
        df_j.at[idx, "Rendement_Pct"] = round(
            (row["SL"] / row["Prix_Entree"] - 1) * 100, 2
        )
        break
      elif bougie["high"] >= row["TP"]:
        df_j.at[idx, "Statut"] = "GAGNE (TP)"
        df_j.at[idx, "Rendement_Pct"] = round(
            (row["TP"] / row["Prix_Entree"] - 1) * 100, 2
        )
        break

  aujourdhui = date_paris()
  if nouvelles_alertes:
    for alerte in nouvelles_alertes:
      deja_present = (
          (df_j["Date"] == aujourdhui) & (df_j["Ticker"] == alerte["Ticker"])
      ).any()
      if not deja_present:
        nouvelle_ligne = pd.DataFrame([{
            "Date": aujourdhui,
            "Ticker": alerte["Ticker"],
            "Prix_Entree": round(alerte["Prix"], 2),
            "SL": round(alerte["SL"], 2),
            "TP": round(alerte["TP"], 2),
            "Proba_IA": round(alerte["Proba"] * 100, 1),
            "Statut": "EN COURS",
            "Rendement_Pct": 0.0,
        }])
        df_j = pd.concat([df_j, nouvelle_ligne], ignore_index=True)

  df_j.to_csv(JOURNAL_FILE, index=False)
  return df_j
