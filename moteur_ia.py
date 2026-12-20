import os
import requests
import pandas as pd
import numpy as np
import pandas_ta as ta
from datetime import datetime
from zoneinfo import ZoneInfo
from xgboost import XGBClassifier

CACHE_DIR = "cache_donnees"
JOURNAL_FILE = "historique_alertes.csv"
os.makedirs(CACHE_DIR, exist_ok=True)

def date_paris():
    return datetime.now(ZoneInfo("Europe/Paris")).strftime("%Y-%m-%d")

def charger_avec_cache(symbol, api_fmp="", intervalle="1d"):
    config_tf = {
        "15m": ("60d", "15m"),
        "1h": ("730d", "1h"),
        "4h": ("730d", "1h"),
        "1d": ("5y", "1d"),
        "1wk": ("5y", "1wk"),
        "1mo": ("10y", "1mo"),
    }
    range_yf, interv_yf = config_tf.get(intervalle, ("5y", "1d"))
    fichier_cache = os.path.join(CACHE_DIR, f"{symbol.replace('^', 'IND_')}_{intervalle}.parquet")
    aujourdhui = date_paris()

    if os.path.exists(fichier_cache) and intervalle in ["1d", "1wk", "1mo"]:
        df_cache = pd.read_parquet(fichier_cache)
        if len(df_cache) > 0 and str(df_cache["time"].iloc[-1])[:10] == aujourdhui:
            return df_cache

    domaine = "query1.finance" + ".yahoo.com"
    url = f"https://{domaine}/v8/finance/chart/{symbol}"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    try:
        resp = requests.get(url, params={"range": range_yf, "interval": interv_yf}, headers=headers, timeout=15).json()
        result = resp["chart"]["result"][0]
        timestamps = result["timestamp"]
        quote = result["indicators"]["quote"][0]
        dt_paris = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("Europe/Paris")
        fmt_date = "%Y-%m-%d %H:%M" if intervalle in ["15m", "1h", "4h"] else "%Y-%m-%d"

        df = pd.DataFrame({
            "dt": dt_paris,
            "time": dt_paris.strftime(fmt_date),
            "open": quote["open"], "high": quote["high"],
            "low": quote["low"], "close": quote["close"], "volume": quote["volume"]
        }).dropna(subset=["close"])

        if intervalle == "4h" and len(df) > 0:
            df = df.set_index("dt").resample("4h").agg({
                "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
            }).dropna(subset=["close"]).reset_index()
            df["time"] = df["dt"].dt.strftime("%Y-%m-%d %H:%M")

        df = df.drop(columns=["dt"], errors="ignore").drop_duplicates(subset=["time"]).reset_index(drop=True)
        if len(df) > 0:
            df.to_parquet(fichier_cache, index=False)
            return df
    except Exception:
        return None
    return None

def recuperer_avis_brokers(symbol, api_fmp=""):
    try:
        import yfinance as yf
        info = yf.Ticker(symbol).info
        cible_moy = info.get("targetMeanPrice")
        if cible_moy:
            reco = str(info.get("recommendationKey", "N/A")).replace("_", " ").upper()
            return {
                "reco": reco,
                "cible_moy": float(cible_moy),
                "cible_haute": float(info.get("targetHighPrice")) if info.get("targetHighPrice") else None,
                "cible_basse": float(info.get("targetLowPrice")) if info.get("targetLowPrice") else None,
                "nb": int(info.get("numberOfAnalystOpinions", 0)),
            }
    except Exception:
        pass
    return None

def calculer_regression_canaux(df, periode=100):
    n = min(len(df), int(periode))
    y = df["close"].iloc[-n:].values
    x = np.arange(n)
    pente, ordonnee = np.polyfit(x, y, 1)
    droite = pente * x + ordonnee
    ecart_type = np.std(y - droite)
    return {
        "times": df["time"].iloc[-n:].values, "mid": droite,
        "up1": droite + 1.0 * ecart_type, "up2": droite + 2.0 * ecart_type,
        "dn1": droite - 1.0 * ecart_type, "dn2": droite - 2.0 * ecart_type,
    }
def calculer_ml_rsi_zeiierman(df, rsi_base=14, memory_depth=500, k_neighbors=8, st_mult_base=1.5, atr_factor=0.5):
    def scale01(s, length=100):
        lo = s.rolling(length, min_periods=10).min()
        hi = s.rolling(length, min_periods=10).max()
        return ((s - lo) / (hi - lo).replace(0, np.nan)).fillna(0.5)

    close = df["close"]
    r_osc = ta.rsi(close, length=rsi_base).fillna(50.0)
    r_fast = ta.rsi(close, length=max(2, round(rsi_base / 2))).fillna(50.0)
    r_slow = ta.rsi(close, length=rsi_base * 2).fillna(50.0)
    atr_val = ta.atr(df["high"], df["low"], close, length=14).bfill()

    step_len = 3
    f_val = r_osc / 100.0
    f_slp = scale01(r_osc - r_osc.shift(step_len), 100)
    f_acc = scale01((r_osc - r_osc.shift(step_len)) - (r_osc.shift(step_len) - r_osc.shift(2 * step_len)), 100)
    f_mid = (r_osc - 50.0).abs() / 50.0
    f_pct = r_osc.rolling(100, min_periods=10).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False).fillna(0.5)
    f_chn = scale01(r_osc.rolling(14, min_periods=5).std(), 100)
    f_spr = scale01(r_fast - r_slow, 100)
    f_reg = scale01(ta.ema(r_osc, length=20) - 50.0, 100)

    X = np.column_stack([f_val, f_slp, f_acc, f_mid, f_pct, f_chn, f_spr, f_reg])

    horizon = 4
    move_fwd = close - close.shift(horizon)
    band_fwd = atr_factor * atr_val.shift(horizon)
    outcomes = np.where(move_fwd > 2 * band_fwd, 3,
               np.where(move_fwd > band_fwd, 2,
               np.where(move_fwd > 0, 1,
               np.where(move_fwd < -2 * band_fwd, -3,
               np.where(move_fwd < -band_fwd, -2,
               np.where(move_fwd < 0, -1, 0))))))

    n = len(df)
    ml_rsi = r_osc.values.copy()
    ml_conf = np.zeros(n)
    ml_bias = np.zeros(n, dtype=int)
    w_auto = np.ones(8)

    for i in range(60, n):
        start_idx = max(0, i - memory_depth)
        end_idx = i - horizon
        if end_idx <= start_idx + 20:
            continue
        idx_bank = np.arange(start_idx, end_idx, 4)
        X_bank = X[idx_bank]
        y_bank = outcomes[idx_bank]

        bull_mask = y_bank > 0
        bear_mask = y_bank < 0
        if bull_mask.sum() > 2 and bear_mask.sum() > 2:
            mB, mBe = X_bank[bull_mask].mean(axis=0), X_bank[bear_mask].mean(axis=0)
            vB, vBe = X_bank[bull_mask].var(axis=0), X_bank[bear_mask].var(axis=0)
            fish = ((mB - mBe) ** 2) / (vB + vBe + 1e-6)
            max_f = fish.max()
            if max_f > 0:
                w_auto = np.maximum(0.5, (fish / max_f) * 10.0)

        gaps = np.sum(w_auto * np.log1p(np.abs(X_bank - X[i])), axis=1)
        k_eff = min(k_neighbors, len(gaps))
        nn_idx = np.argpartition(gaps, k_eff - 1)[:k_eff]
        nn_gaps = gaps[nn_idx]
        nn_cls = y_bank[nn_idx]

        weights_vote = 1.0 / (1.0 + nn_gaps)
        tot_w = weights_vote.sum()
        if tot_w > 0:
            score = np.sum(nn_cls * weights_vote) / (3.0 * tot_w)
            ml_bias[i] = 1 if score > 0.05 else (-1 if score < -0.05 else 0)
            agree = np.mean(np.sign(nn_cls) == ml_bias[i]) if ml_bias[i] != 0 else 0.0
            ml_conf[i] = agree * 100.0
            ml_rsi[i] = np.clip(r_osc.iloc[i] + score * 18.0, 0.0, 100.0)

    df["ML_RSI"] = pd.Series(ml_rsi, index=df.index).ewm(span=3).mean()
    df["ML_RSI_SIG"] = df["ML_RSI"].rolling(14, min_periods=1).mean()
    df["ML_CONF"] = ml_conf
    df["ML_BIAS"] = ml_bias

    ema_f = ta.ema(close, length=12)
    ema_s = ta.ema(close, length=50)
    chop_now = ((ema_f - ema_s).abs() / atr_val.replace(0, np.nan)) < 0.5
    atr_st = ta.atr(df["high"], df["low"], close, length=10).bfill()
    atr_pct = atr_val.rolling(100, min_periods=10).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100, raw=False).fillna(50)
    vol_healthy = (atr_pct >= 20) & (atr_pct <= 85)

    hl2 = (df["high"] + df["low"]) / 2.0
    mult_adapt = st_mult_base * (1.25 - 0.5 * (ml_conf / 100.0)) * np.where(chop_now, 1.3, 1.0)
    upper_basic = hl2 + mult_adapt * atr_st
    lower_basic = hl2 - mult_adapt * atr_st

    st_dir = np.ones(n, dtype=int)
    st_line = lower_basic.values.copy()
    for i in range(1, n):
        if close.iloc[i] > upper_basic.iloc[i - 1]:
            st_dir[i] = 1
        elif close.iloc[i] < lower_basic.iloc[i - 1]:
            st_dir[i] = -1
        else:
            st_dir[i] = st_dir[i - 1]
        st_line[i] = max(lower_basic.iloc[i], st_line[i - 1]) if st_dir[i] == 1 else min(upper_basic.iloc[i], st_line[i - 1])

    df["ML_ST"] = st_line
    df["ML_ST_DIR"] = st_dir
    df["ML_LONG"] = ((df["ML_BIAS"] == 1) & (df["ML_CONF"] >= 50) & (df["ML_ST_DIR"] == 1) & (~chop_now) & vol_healthy).astype(int)
    df["ML_SHORT"] = ((df["ML_BIAS"] == -1) & (df["ML_CONF"] >= 50) & (df["ML_ST_DIR"] == -1) & (~chop_now) & vol_healthy).astype(int)
    return df
def calculer_triple_barrier(df, horizon, mult_tp=3.0, mult_sl=2.0):
    targets = np.zeros(len(df))
    closes, highs, lows, atrs = df["close"].values, df["high"].values, df["low"].values, df["ATR"].values
    for i in range(len(df) - horizon):
        if np.isnan(atrs[i]) or atrs[i] == 0:
            continue
        tp, sl = closes[i] + (mult_tp * atrs[i]), closes[i] - (mult_sl * atrs[i])
        for j in range(1, horizon + 1):
            if lows[i + j] <= sl:
                targets[i] = 0
                break
            if highs[i + j] >= tp:
                targets[i] = 1
                break
    return targets

def executer_pipeline_ia(df_raw, api_fmp="", horizon=5, seuil=0.62, options=None):
    if options is None:
        options = {"TRIPLE_BARRIER": True, "FILTRE_CAC40": True, "META_LABELING": False, "MODE_PEA": True, "SQUEEZE_BOLLINGER": True, "CROISEMENT_2_12": True, "SWING_PIVOTS": True, "SENSIBILITE_SWING": 5, "USE_ML_RSI": True}
    df = df_raw.copy()
    df["EMA_2"] = ta.ema(df["close"], length=2)
    df["EMA_12"] = ta.ema(df["close"], length=12)
    df["EMA_20"] = ta.ema(df["close"], length=20)
    df["EMA_50"] = ta.ema(df["close"], length=50)
    df["RSI"] = ta.rsi(df["close"], length=14)
    df["ATR"] = ta.atr(df["high"], df["low"], df["close"], length=14)
    df["MM2_SUP_MM12"] = (df["EMA_2"] > df["EMA_12"]).astype(int)
    df["CROISEMENT_HAUSSIER_2_12"] = ((df["EMA_2"] > df["EMA_12"]) & (df["EMA_2"].shift(1) <= df["EMA_12"].shift(1))).astype(int)
    df["CROISEMENT_BAISSIER_2_12"] = ((df["EMA_2"] < df["EMA_12"]) & (df["EMA_2"].shift(1) >= df["EMA_12"].shift(1))).astype(int)
    macd = ta.macd(df["close"])
    df["MACD_HIST"] = macd.iloc[:, 1] if macd is not None else 0.0
    df["DIST_EMA20"] = (df["close"] - df["EMA_20"]) / df["EMA_20"].replace(0, np.nan)
    df["ECART_2_12"] = (df["EMA_2"] - df["EMA_12"]) / df["EMA_12"].replace(0, np.nan)
    df["MOMENTUM"] = df["close"].pct_change(5)
    vol_mean = df["volume"].rolling(20).mean().replace(0, np.nan)
    df["VOL_RATIO"] = (df["volume"] / vol_mean).fillna(1.0)

    if options.get("USE_ML_RSI", True):
        df = calculer_ml_rsi_zeiierman(df, rsi_base=int(options.get("ML_RSI_LEN", 14)), memory_depth=int(options.get("ML_MEM", 500)), k_neighbors=int(options.get("ML_K", 8)))

    sens = int(options.get("SENSIBILITE_SWING", 5))
    fenetre = max(5, 32 - (sens * 2))
    rsi_bas, rsi_haut = 30 + (sens * 2), 72 - (sens * 2)
    min_f, max_f = df["low"].rolling(fenetre).min(), df["high"].rolling(fenetre).max()
    creux_recent = (df["low"].rolling(4).min() <= min_f * 1.015) & (df["RSI"].rolling(4).min() < rsi_bas)
    sommet_recent = (df["high"].rolling(4).max() >= max_f * 0.985) & (df["RSI"].rolling(4).max() > rsi_haut)
    df["SWING_BUY"] = (creux_recent & (df["CROISEMENT_HAUSSIER_2_12"] == 1)).astype(int)
    df["SWING_SELL"] = (sommet_recent & (df["CROISEMENT_BAISSIER_2_12"] == 1)).astype(int)

    features = ["RSI", "MACD_HIST", "DIST_EMA20", "ECART_2_12", "MOMENTUM", "VOL_RATIO"]
    bb = ta.bbands(df["close"], length=20, std=2.0)
    if bb is not None and bb.shape[1] >= 4:
        df["BB_WIDTH"] = bb.iloc[:, 3].fillna(0)
        df["EN_SQUEEZE"] = (df["BB_WIDTH"] < df["BB_WIDTH"].rolling(50).quantile(0.25)).astype(int)
    else:
        df["BB_WIDTH"], df["EN_SQUEEZE"] = 0.0, 0
    if options.get("SQUEEZE_BOLLINGER"):
        features.append("BB_WIDTH")
    cac_haussier = True
    if options.get("FILTRE_CAC40"):
        df_cac = charger_avec_cache("^FCHI", api_fmp)
        if df_cac is not None and len(df_cac) > 200:
            df_cac["CAC_MM200"] = ta.ema(df_cac["close"], length=200)
            df_cac["CAC_MOM"] = df_cac["close"].pct_change(5).fillna(0)
            df_cac["CAC_REGIME"] = (df_cac["close"] > df_cac["CAC_MM200"]).astype(int)
            df = pd.merge(df, df_cac[["time", "CAC_MOM", "CAC_REGIME"]], on="time", how="left")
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
        df["target"] = np.where(df["futur_ret"].isna(), np.nan, (df["futur_ret"] > 0.005).astype(int))
    df["signal_primaire"] = ((df["close"] > df["EMA_20"]) & (df["RSI"] < 70)).astype(int) if options.get("META_LABELING") else 1
    if options.get("META_LABELING"):
        features.append("signal_primaire")
    df_clean = df.dropna(subset=features + ["target"]).copy()
    if len(df_clean) < 80 or df_clean["target"].nunique() < 2:
        df["proba_ia"], df["signal"], df["position_simulee"] = np.nan, 0, 0
        return df, 0.0, cac_haussier
    n = len(df_clean)
    start_train = int(n * 0.5)
    step = max(15, int((n - start_train) / 4))
    probas_wf = pd.Series(index=df_clean.index, dtype=float)
    for i in range(start_train, n, step):
        train_s, test_s = df_clean.iloc[:i], df_clean.iloc[i:min(i + step, n)]
        if len(test_s) == 0 or train_s["target"].nunique() < 2:
            continue
        m = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, eval_metric="logloss")
        m.fit(train_s[features], train_s["target"])
        probas_wf.loc[test_s.index] = m.predict_proba(test_s[features])[:, 1]
    model_final = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, eval_metric="logloss")
    model_final.fit(df_clean[features], df_clean["target"])
    derniere = df.dropna(subset=features).iloc[[-1]]
    proba_actuelle = float(model_final.predict_proba(derniere[features])[0, 1])
    df["proba_ia"], df["signal"], df["position_simulee"] = probas_wf, 0, 0
    use_2_12 = options.get("CROISEMENT_2_12", True)
    if options.get("MODE_PEA", True):
        en_position, jours_en_pos, prix_stop, prix_tp = False, 0, 0.0, 0.0
        for idx in df.index:
            if pd.isna(df.at[idx, "proba_ia"]):
                continue
            p_ia, cours, bas, haut, atr = df.at[idx, "proba_ia"], df.at[idx, "close"], df.at[idx, "low"], df.at[idx, "high"], df.at[idx, "ATR"]
            cac_ok = (df.at[idx, "CAC_REGIME"] == 1) if (options.get("FILTRE_CAC40") and "CAC_REGIME" in df.columns) else True
            sig_prim = df.at[idx, "signal_primaire"] == 1
            mm2_ok_achat = (df.at[idx, "MM2_SUP_MM12"] == 1) if use_2_12 else True
            mm2_croise_baisse = (df.at[idx, "CROISEMENT_BAISSIER_2_12"] == 1) if use_2_12 else False
            if not en_position:
                if p_ia >= seuil and sig_prim and cac_ok and mm2_ok_achat:
                    en_position, jours_en_pos = True, 0
                    prix_stop, prix_tp = cours - 2.0 * atr, cours + 3.0 * atr
                    df.at[idx, "signal"], df.at[idx, "position_simulee"] = 1, 1
            else:
                jours_en_pos += 1
                df.at[idx, "position_simulee"] = 1
                en_squeeze = (df.at[idx, "EN_SQUEEZE"] == 1) if options.get("SQUEEZE_BOLLINGER") else False
                if mm2_croise_baisse or bas <= prix_stop or haut >= prix_tp or (jours_en_pos >= horizon and not en_squeeze):
                    en_position = False
                    df.at[idx, "signal"], df.at[idx, "position_simulee"] = -1, 0
    else:
        cond_achat = (df["proba_ia"] >= seuil) & (df["signal_primaire"] == 1)
        cond_vente = df["proba_ia"] <= (1 - seuil)
        if use_2_12:
            cond_achat = cond_achat & (df["MM2_SUP_MM12"] == 1)
            cond_vente = cond_vente & (df["MM2_SUP_MM12"] == 0)
        if options.get("FILTRE_CAC40") and "CAC_REGIME" in df.columns:
            cond_achat = cond_achat & (df["CAC_REGIME"] == 1)
        if options.get("SQUEEZE_BOLLINGER"):
            cond_vente = cond_vente & (df["EN_SQUEEZE"] == 0)
        df.loc[cond_achat, "signal"] = 1
        df.loc[cond_vente, "signal"] = -1
        df["position_simulee"] = df["signal"].replace(0, np.nan).ffill().fillna(0)
    if options.get("FILTRE_CAC40") and not cac_haussier:
        proba_actuelle = min(proba_actuelle, 0.49)
    if use_2_12 and df["MM2_SUP_MM12"].iloc[-1] == 0:
        proba_actuelle = min(proba_actuelle, 0.49)
    return df, proba_actuelle, cac_haussier

def mettre_a_jour_journal(api_fmp="", nouvelles_alertes=None):
    cols = ["Date", "Ticker", "Prix_Entree", "SL", "TP", "Proba_IA", "Statut", "Rendement_Pct"]
    df_j = pd.read_csv(JOURNAL_FILE) if os.path.exists(JOURNAL_FILE) else pd.DataFrame(columns=cols)
    for idx, row in df_j[df_j["Statut"] == "EN COURS"].iterrows():
        df_hist = charger_avec_cache(row["Ticker"], api_fmp)
        if df_hist is None:
            continue
        apres = df_hist[df_hist["time"] > str(row["Date"])]
        for _, bougie in apres.iterrows():
            if bougie["low"] <= row["SL"]:
                df_j.at[idx, "Statut"] = "PERDU (SL)"
                df_j.at[idx, "Rendement_Pct"] = round((row["SL"] / row["Prix_Entree"] - 1) * 100, 2)
                break
            elif bougie["high"] >= row["TP"]:
                df_j.at[idx, "Statut"] = "GAGNE (TP)"
                df_j.at[idx, "Rendement_Pct"] = round((row["TP"] / row["Prix_Entree"] - 1) * 100, 2)
                break
    aujourdhui = date_paris()
    if nouvelles_alertes:
        for alerte in nouvelles_alertes:
            deja_present = ((df_j["Date"] == aujourdhui) & (df_j["Ticker"] == alerte["Ticker"])).any()
            if not deja_present:
                nouvelle_ligne = pd.DataFrame([{"Date": aujourdhui, "Ticker": alerte["Ticker"], "Prix_Entree": round(alerte["Prix"], 2), "SL": round(alerte["SL"], 2), "TP": round(alerte["TP"], 2), "Proba_IA": round(alerte["Proba"] * 100, 1), "Statut": "EN COURS", "Rendement_Pct": 0.0}])
                df_j = pd.concat([df_j, nouvelle_ligne], ignore_index=True)
    df_j.to_csv(JOURNAL_FILE, index=False)
    return df_j
