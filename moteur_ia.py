import os
import json
import requests
import pandas as pd
import numpy as np
import pandas_ta as ta
from datetime import datetime
from zoneinfo import ZoneInfo
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

CACHE_DIR = "cache_donnees"
JOURNAL_FILE = "historique_alertes.csv"
TOP3_FILE = "top3_reglages.json"
os.makedirs(CACHE_DIR, exist_ok=True)

def date_paris():
    return datetime.now(ZoneInfo("Europe/Paris")).strftime("%Y-%m-%d")

def charger_avec_cache(symbol, api_fmp="", intervalle="1d"):
    config_tf = {
        "15m": ("60d", "15m"), "1h": ("730d", "1h"), "4h": ("730d", "1h"),
        "1d": ("5y", "1d"), "1wk": ("5y", "1wk"), "1mo": ("10y", "1mo"),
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
            "dt": dt_paris, "time": dt_paris.strftime(fmt_date),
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
def verifier_prochains_resultats(symbol):
    try:
        import yfinance as yf
        cal = yf.Ticker(symbol).calendar
        if isinstance(cal, dict) and "Earnings Date" in cal and len(cal["Earnings Date"]) > 0:
            prochaine_date = pd.to_datetime(cal["Earnings Date"][0]).date()
            aujourdhui = datetime.now(ZoneInfo("Europe/Paris")).date()
            jours = (prochaine_date - aujourdhui).days
            if 0 <= jours <= 3:
                return True, f"Résultats dans {jours}j ({prochaine_date})"
    except Exception:
        pass
    return False, ""

def recuperer_avis_brokers(symbol, api_fmp=""):
    try:
        import yfinance as yf
        info = yf.Ticker(symbol).info
        cible_moy = info.get("targetMeanPrice")
        if cible_moy:
            reco = str(info.get("recommendationKey", "N/A")).replace("_", " ").upper()
            return {
                "reco": reco, "cible_moy": float(cible_moy),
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

def charger_top3(cle_actif):
    if os.path.exists(TOP3_FILE):
        try:
            with open(TOP3_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get(cle_actif, [])
        except Exception:
            return []
    return []

def sauvegarder_top3(cle_actif, nouveaux_candidats):
    data = {}
    if os.path.exists(TOP3_FILE):
        try:
            with open(TOP3_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {}
    existants = data.get(cle_actif, [])
    tous = existants + nouveaux_candidats
    uniques = {}
    for item in tous:
        sig = f"{item['horizon']}_{item['seuil']}_{item['mult_atr']}_{item['mult_sl']}_{item['mult_tp']}_{item.get('ema_f', 2)}_{item.get('ema_s', 12)}_{item.get('max_depth', 3)}"
        if sig not in uniques or item["score"] > uniques[sig]["score"]:
            uniques[sig] = item
    tries = sorted(uniques.values(), key=lambda x: x["score"], reverse=True)[:3]
    data[cle_actif] = tries
    with open(TOP3_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return tries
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

def calculer_cibles_extremums(df, horizon=6, mult_atr=1.5):
    n = len(df)
    target_buy, target_sell = np.zeros(n), np.zeros(n)
    closes, highs, lows, atrs = df["close"].values, df["high"].values, df["low"].values, df["ATR"].values
    for i in range(5, n - horizon):
        if np.isnan(atrs[i]) or atrs[i] == 0:
            continue
        est_creux_local = lows[i] <= np.min(lows[i - 4:i + 3]) * 1.005
        max_futur, min_futur = np.max(highs[i + 1:i + horizon + 1]), np.min(lows[i + 1:i + horizon + 1])
        if est_creux_local and (max_futur - closes[i]) >= mult_atr * atrs[i] and min_futur >= lows[i] - 0.8 * atrs[i]:
            target_buy[i] = 1
        est_sommet_local = highs[i] >= np.max(highs[i - 4:i + 3]) * 0.995
        if est_sommet_local and (closes[i] - min_futur) >= mult_atr * atrs[i] and max_futur <= highs[i] + 0.8 * atrs[i]:
            target_sell[i] = 1
    return target_buy, target_sell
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
    ml_rsi, ml_conf, ml_bias, w_auto = r_osc.values.copy(), np.zeros(n), np.zeros(n, dtype=int), np.ones(8)

    for i in range(60, n):
        start_idx, end_idx = max(0, i - memory_depth), i - horizon
        if end_idx <= start_idx + 20:
            continue
        idx_bank = np.arange(start_idx, end_idx, 4)
        X_bank, y_bank = X[idx_bank], outcomes[idx_bank]
        bull_mask, bear_mask = y_bank > 0, y_bank < 0
        if bull_mask.sum() > 2 and bear_mask.sum() > 2:
            mB, mBe = X_bank[bull_mask].mean(axis=0), X_bank[bear_mask].mean(axis=0)
            vB, vBe = X_bank[bull_mask].var(axis=0), X_bank[bear_mask].var(axis=0)
            fish = ((mB - mBe) ** 2) / (vB + vBe + 1e-6)
            if fish.max() > 0:
                w_auto = np.maximum(0.5, (fish / fish.max()) * 10.0)

        gaps = np.sum(w_auto * np.log1p(np.abs(X_bank - X[i])), axis=1)
        k_eff = min(k_neighbors, len(gaps))
        nn_idx = np.argpartition(gaps, k_eff - 1)[:k_eff]
        nn_gaps, nn_cls = gaps[nn_idx], y_bank[nn_idx]
        weights_vote = 1.0 / (1.0 + nn_gaps)
        tot_w = weights_vote.sum()
        if tot_w > 0:
            score = np.sum(nn_cls * weights_vote) / (3.0 * tot_w)
            ml_bias[i] = 1 if score > 0.05 else (-1 if score < -0.05 else 0)
            ml_conf[i] = (np.mean(np.sign(nn_cls) == ml_bias[i]) * 100.0) if ml_bias[i] != 0 else 0.0
            ml_rsi[i] = np.clip(r_osc.iloc[i] + score * 18.0, 0.0, 100.0)

    df["ML_RSI"] = pd.Series(ml_rsi, index=df.index).ewm(span=3).mean()
    df["ML_RSI_SIG"] = df["ML_RSI"].rolling(14, min_periods=1).mean()
    df["ML_CONF"], df["ML_BIAS"] = ml_conf, ml_bias

    ema_f, ema_s = ta.ema(close, length=12), ta.ema(close, length=50)
    chop_now = ((ema_f - ema_s).abs() / atr_val.replace(0, np.nan)) < 0.5
    atr_st = ta.atr(df["high"], df["low"], close, length=10).bfill()
    atr_pct = atr_val.rolling(100, min_periods=10).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100, raw=False).fillna(50)
    vol_healthy = (atr_pct >= 20) & (atr_pct <= 85)
    hl2 = (df["high"] + df["low"]) / 2.0
    mult_adapt = st_mult_base * (1.25 - 0.5 * (ml_conf / 100.0)) * np.where(chop_now, 1.3, 1.0)
    upper_basic, lower_basic = hl2 + mult_adapt * atr_st, hl2 - mult_adapt * atr_st

    st_dir, st_line = np.ones(n, dtype=int), lower_basic.values.copy()
    for i in range(1, n):
        st_dir[i] = 1 if close.iloc[i] > upper_basic.iloc[i - 1] else (-1 if close.iloc[i] < lower_basic.iloc[i - 1] else st_dir[i - 1])
        st_line[i] = max(lower_basic.iloc[i], st_line[i - 1]) if st_dir[i] == 1 else min(upper_basic.iloc[i], st_line[i - 1])

    df["ML_ST"], df["ML_ST_DIR"] = st_line, st_dir
    return df
def preparer_features(df_raw, api_fmp="", horizon=5, options=None):
    if options is None:
        options = {}
    mult_atr = float(options.get("MULT_ATR", 1.5))
    mult_sl = float(options.get("MULT_SL", 2.0))
    mult_tp = float(options.get("MULT_TP", 3.0))
    ema_f_len = int(options.get("EMA_FAST", 2))
    ema_s_len = int(options.get("EMA_SLOW", 12))
    rsi_len = int(options.get("RSI_LEN", 14))
    atr_len = int(options.get("ATR_LEN", 14))
    bb_len = int(options.get("BB_LEN", 20))
    bb_std = float(options.get("BB_STD", 2.0))
    st_mult = float(options.get("ST_MULT", 1.5))
    periode_reg = int(options.get("PERIODE_REG", 100))

    df = df_raw.copy()
    df["EMA_2"] = ta.ema(df["close"], length=ema_f_len)
    df["EMA_12"] = ta.ema(df["close"], length=ema_s_len)
    df["EMA_20"] = ta.ema(df["close"], length=20)
    df["EMA_50"] = ta.ema(df["close"], length=50)
    df["EMA_200"] = ta.ema(df["close"], length=200).bfill()
    df["RSI"] = ta.rsi(df["close"], length=rsi_len)
    df["ATR"] = ta.atr(df["high"], df["low"], df["close"], length=atr_len).bfill()
    adx_df = ta.adx(df["high"], df["low"], df["close"], length=14)
    df["ADX"] = adx_df.iloc[:, 0].fillna(20.0) if adx_df is not None else 20.0

    # 6 Variables Pures Orthogonales (Anti-Overfitting)
    df["TREND_200_ATR"] = ((df["close"] - df["EMA_200"]) / df["ATR"].replace(0, np.nan)).fillna(0.0)
    win_reg = max(15, min(periode_reg, 100))
    reg_mean = df["close"].rolling(win_reg, min_periods=10).mean()
    reg_std = df["close"].rolling(win_reg, min_periods=10).std().replace(0, np.nan)
    df["REG_ZSCORE"] = ((df["close"] - reg_mean) / reg_std).fillna(0.0)

    df = calculer_ml_rsi_zeiierman(df, rsi_base=int(options.get("ML_RSI_LEN", 14)), memory_depth=int(options.get("ML_MEM", 500)), k_neighbors=int(options.get("ML_K", 8)), st_mult_base=st_mult)

    bb = ta.bbands(df["close"], length=bb_len, std=bb_std)
    if bb is not None and bb.shape[1] >= 4:
        df["BB_WIDTH"] = bb.iloc[:, 3].fillna(0)
        df["EN_SQUEEZE"] = (df["BB_WIDTH"] < df["BB_WIDTH"].rolling(50).quantile(0.25)).astype(int)
    else:
        df["BB_WIDTH"], df["EN_SQUEEZE"] = 0.0, 0

    range_bougie = (df["high"] - df["low"]).replace(0, np.nan)
    corps_bas = np.minimum(df["open"], df["close"])
    meche_basse = ((corps_bas - df["low"]) / range_bougie).fillna(0.0)
    vol_ratio = (df["volume"] / df["volume"].rolling(20).mean().replace(0, np.nan)).fillna(1.0)
    df["VOL_REJET"] = vol_ratio * (1.0 + meche_basse)
    df["MOMENTUM"] = df["close"].pct_change(5).fillna(0.0)

    df["MM2_SUP_MM12"] = (df["EMA_2"] > df["EMA_12"]).astype(int)
    df["CROISEMENT_HAUSSIER_2_12"] = ((df["EMA_2"] > df["EMA_12"]) & (df["EMA_2"].shift(1) <= df["EMA_12"].shift(1))).astype(int)
    df["CROISEMENT_BAISSIER_2_12"] = ((df["EMA_2"] < df["EMA_12"]) & (df["EMA_2"].shift(1) >= df["EMA_12"].shift(1))).astype(int)

    sens = int(options.get("SENSIBILITE_SWING", 5))
    fenetre, rsi_bas, rsi_haut = max(5, 32 - (sens * 2)), 30 + (sens * 2), 72 - (sens * 2)
    min_f, max_f = df["low"].rolling(fenetre).min(), df["high"].rolling(fenetre).max()
    creux_recent = (df["low"].rolling(4).min() <= min_f * 1.015) & (df["RSI"].rolling(4).min() < rsi_bas)
    sommet_recent = (df["high"].rolling(4).max() >= max_f * 0.985) & (df["RSI"].rolling(4).max() > rsi_haut)
    df["SWING_BUY"] = (creux_recent & (df["CROISEMENT_HAUSSIER_2_12"] == 1)).astype(int)
    df["SWING_SELL"] = (sommet_recent & (df["CROISEMENT_BAISSIER_2_12"] == 1)).astype(int)

    features = ["TREND_200_ATR", "REG_ZSCORE", "ML_RSI", "BB_WIDTH", "VOL_REJET", "ADX"]
    cac_haussier = True
    if options.get("FILTRE_CAC40"):
        df_cac = charger_avec_cache("^FCHI", api_fmp)
        if df_cac is not None and len(df_cac) > 200:
            df_cac["CAC_MM200"] = ta.ema(df_cac["close"], length=200)
            df_cac["CAC_MOM"] = df_cac["close"].pct_change(5).fillna(0)
            df_cac["CAC_REGIME"] = (df_cac["close"] > df_cac["CAC_MM200"]).astype(int)
            df = pd.merge(df, df_cac[["time", "CAC_MOM", "CAC_REGIME"]], on="time", how="left")
            df["CAC_MOM"], df["CAC_REGIME"] = df["CAC_MOM"].ffill().fillna(0), df["CAC_REGIME"].ffill().fillna(1)
            df["FORCE_REL_CAC"] = df["MOMENTUM"] - df["CAC_MOM"]
            features.append("FORCE_REL_CAC")
            cac_haussier = bool(df["CAC_REGIME"].iloc[-1] == 1)

    if options.get("MODE_EXTREMUMS", True):
        t_buy, t_sell = calculer_cibles_extremums(df, horizon=max(4, horizon), mult_atr=mult_atr)
        df["target"], df["target_sell"] = t_buy, t_sell
        df.iloc[-horizon:, df.columns.get_loc("target")] = np.nan
        df.iloc[-horizon:, df.columns.get_loc("target_sell")] = np.nan
    elif options.get("TRIPLE_BARRIER"):
        df["target"] = calculer_triple_barrier(df, horizon, mult_tp=mult_tp, mult_sl=mult_sl)
        df["target_sell"] = 0.0
        df.iloc[-horizon:, df.columns.get_loc("target")] = np.nan
    else:
        df["futur_ret"] = df["close"].shift(-horizon) / df["close"] - 1
        df["target"] = np.where(df["futur_ret"].isna(), np.nan, (df["futur_ret"] > 0.005).astype(int))
        df["target_sell"] = 0.0

    return df, features, cac_haussier
def executer_pipeline_ia(df_raw, api_fmp="", horizon=5, seuil=0.62, options=None):
    if options is None:
        options = {}
    mult_sl = float(options.get("MULT_SL", 2.0))
    mult_tp = float(options.get("MULT_TP", 3.0))
    max_depth = int(options.get("MAX_DEPTH", 3))
    mode_extremums = options.get("MODE_EXTREMUMS", True)
    sortie_fractionnee = options.get("SORTIE_FRACTIONNEE", True)

    df, features, cac_haussier = preparer_features(df_raw, api_fmp, horizon=horizon, options=options)
    df_clean = df.dropna(subset=features + ["target"]).copy()
    if len(df_clean) < 80 or df_clean["target"].nunique() < 2:
        df["proba_ia"], df["proba_vente"], df["signal"], df["position_simulee"] = np.nan, np.nan, 0, 0.0
        return df, 0.0, cac_haussier

    # Entraînement Global Multi-Actions CAC 40 (élimine l'overfitting sur 1 seul titre)
    df_train_global = df_clean.copy()
    if options.get("TRAIN_MULTI_ACTIONS", True):
        panier_cac = ["MC.PA", "TTE.PA", "AIR.PA", "SAN.PA", "OR.PA", "BNP.PA", "SU.PA", "AI.PA", "SAF.PA", "CS.PA"]
        frames = [df_clean]
        for tk in panier_cac:
            df_k = charger_avec_cache(tk, api_fmp, intervalle="1d")
            if df_k is not None and len(df_k) > 250:
                df_k_feat, _, _ = preparer_features(df_k, api_fmp, horizon=horizon, options=options)
                df_k_clean = df_k_feat.dropna(subset=features + ["target"])
                if len(df_k_clean) > 80:
                    frames.append(df_k_clean)
        df_train_global = pd.concat(frames, ignore_index=True)

    n = len(df_clean)
    start_train = int(n * 0.5)
    step = max(15, int((n - start_train) / 4))
    probas_wf, probas_sell_wf = pd.Series(index=df_clean.index, dtype=float), pd.Series(index=df_clean.index, dtype=float)

    for i in range(start_train, n, step):
        train_s, test_s = df_clean.iloc[:i], df_clean.iloc[i:min(i + step, n)]
        if len(test_s) == 0 or train_s["target"].nunique() < 2:
            continue
        poids_pos = max(1.0, (train_s["target"] == 0).sum() / max(1, (train_s["target"] == 1).sum()))
        m_xgb = XGBClassifier(n_estimators=120, max_depth=max_depth, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, scale_pos_weight=poids_pos, random_state=42, eval_metric="logloss")
        m_rf = RandomForestClassifier(n_estimators=100, max_depth=max_depth + 2, class_weight="balanced", random_state=42)
        m_xgb.fit(train_s[features], train_s["target"])
        m_rf.fit(train_s[features], train_s["target"])
        probas_wf.loc[test_s.index] = 0.6 * m_xgb.predict_proba(test_s[features])[:, 1] + 0.4 * m_rf.predict_proba(test_s[features])[:, 1]

        if mode_extremums and train_s["target_sell"].nunique() >= 2:
            poids_sell = max(1.0, (train_s["target_sell"] == 0).sum() / max(1, (train_s["target_sell"] == 1).sum()))
            m_s = XGBClassifier(n_estimators=120, max_depth=max_depth, learning_rate=0.05, scale_pos_weight=poids_sell, random_state=42, eval_metric="logloss")
            m_s.fit(train_s[features], train_s["target_sell"])
            probas_sell_wf.loc[test_s.index] = m_s.predict_proba(test_s[features])[:, 1]

    poids_final = max(1.0, (df_train_global["target"] == 0).sum() / max(1, (df_train_global["target"] == 1).sum()))
    model_xgb = XGBClassifier(n_estimators=150, max_depth=max_depth, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, scale_pos_weight=poids_final, random_state=42, eval_metric="logloss")
    model_rf = RandomForestClassifier(n_estimators=120, max_depth=max_depth + 2, class_weight="balanced", random_state=42)
    model_xgb.fit(df_train_global[features], df_train_global["target"])
    model_rf.fit(df_train_global[features], df_train_global["target"])
    df.attrs["importances"] = dict(zip(features, model_xgb.feature_importances_))

    derniere = df.dropna(subset=features).iloc[[-1]]
    proba_actuelle = float(0.6 * model_xgb.predict_proba(derniere[features])[0, 1] + 0.4 * model_rf.predict_proba(derniere[features])[0, 1])

    proba_vente_act = 0.0
    if mode_extremums and df_clean["target_sell"].nunique() >= 2:
        poids_s_fin = max(1.0, (df_clean["target_sell"] == 0).sum() / max(1, (df_clean["target_sell"] == 1).sum()))
        model_sell = XGBClassifier(n_estimators=120, max_depth=max_depth, learning_rate=0.05, scale_pos_weight=poids_s_fin, random_state=42, eval_metric="logloss")
        model_sell.fit(df_clean[features], df_clean["target_sell"])
        proba_vente_act = float(model_sell.predict_proba(derniere[features])[0, 1])

    df["proba_ia"], df["proba_vente"] = probas_wf, probas_sell_wf.fillna(0.0)
    df.at[df.index[-1], "proba_vente"] = proba_vente_act
    df["signal"], df["position_simulee"] = 0, 0.0
    use_2_12 = options.get("CROISEMENT_2_12", True)

    if options.get("MODE_PEA", True):
        taille_pos, jours_en_pos, prix_entree, prix_stop, prix_tp1, tp1_atteint = 0.0, 0, 0.0, 0.0, 0.0, False
        for idx in df.index:
            if pd.isna(df.at[idx, "proba_ia"]):
                continue
            p_ia, p_v = df.at[idx, "proba_ia"], df.at[idx, "proba_vente"]
            cours, bas, haut, atr = df.at[idx, "close"], df.at[idx, "low"], df.at[idx, "high"], df.at[idx, "ATR"]
            mm2_ok_achat = (df.at[idx, "MM2_SUP_MM12"] == 1) if use_2_12 else True
            mm2_croise_baisse = (df.at[idx, "CROISEMENT_BAISSIER_2_12"] == 1) if use_2_12 else False
            st_baissier = (df.at[idx, "ML_ST_DIR"] == -1) if "ML_ST_DIR" in df.columns else False

            if taille_pos == 0.0:
                if p_ia >= seuil and mm2_ok_achat:
                    taille_pos, jours_en_pos, prix_entree, tp1_atteint = 1.0, 0, cours, False
                    prix_stop = cours - mult_sl * atr
                    prix_tp1 = cours + (mult_tp * 0.65 * atr) if sortie_fractionnee else cours + (mult_tp * atr)
                    df.at[idx, "signal"], df.at[idx, "position_simulee"] = 1, 1.0
            else:
                jours_en_pos += 1
                # Sortie fractionnée 50% au TP1 + Break-Even + Trailing Supertrend sur le reste
                if sortie_fractionnee and not tp1_atteint and haut >= prix_tp1:
                    tp1_atteint = True
                    taille_pos = 0.5
                    prix_stop = max(prix_stop, prix_entree)

                df.at[idx, "position_simulee"] = taille_pos
                sortie_ia_haut = mode_extremums and (p_v >= seuil)
                fin_tendance = (tp1_atteint and st_baissier) or (not tp1_atteint and mm2_croise_baisse)
                if sortie_ia_haut or fin_tendance or bas <= prix_stop or (not sortie_fractionnee and haut >= prix_tp1) or (jours_en_pos >= horizon * 3):
                    taille_pos = 0.0
                    df.at[idx, "signal"], df.at[idx, "position_simulee"] = -1, 0.0
    else:
        cond_achat = (df["proba_ia"] >= seuil)
        cond_vente = (df["proba_vente"] >= seuil) if mode_extremums else (df["proba_ia"] <= (1 - seuil))
        df.loc[cond_achat, "signal"] = 1
        df.loc[cond_vente, "signal"] = -1
        df["position_simulee"] = df["signal"].replace(0, np.nan).ffill().fillna(0.0)

    if use_2_12 and df["MM2_SUP_MM12"].iloc[-1] == 0:
        proba_actuelle = min(proba_actuelle, 0.49)
    return df, proba_actuelle, cac_haussier
def simuler_portefeuille_global(tickers, api_fmp="", capital_init=5000.0, max_lignes=3, frais_pct=0.004, options_base=None):
    if options_base is None:
        options_base = {}
    signaux_dict = {}
    dates_communes = set()

    for t in tickers:
        df_t = charger_avec_cache(t, api_fmp, intervalle="1d")
        if df_t is None or len(df_t) < 150:
            continue
        top3 = charger_top3(f"{t}_1d")
        opt_t = options_base.copy()
        opt_t["TRAIN_MULTI_ACTIONS"] = False
        if top3:
            b = top3[0]
            h_t, s_t = b["horizon"], b["seuil"]
            opt_t.update({"MODE_EXTREMUMS": True, "MULT_ATR": b["mult_atr"], "MULT_SL": b["mult_sl"], "MULT_TP": b["mult_tp"]})
        else:
            h_t, s_t = 5, 0.60
        df_res, _, _ = executer_pipeline_ia(df_t, api_fmp, h_t, s_t, opt_t)
        df_wf = df_res.dropna(subset=["proba_ia"]).set_index("time")
        if len(df_wf) > 30:
            signaux_dict[t] = df_wf
            dates_communes.update(df_wf.index.tolist())

    if not signaux_dict:
        return pd.DataFrame(), {"perf": 0.0, "capital_final": capital_init, "nb_trades": 0, "win_rate": 0.0}

    dates_triees = sorted(list(dates_communes))[-250:]
    cash = capital_init
    positions = {}  # {ticker: {"actions": int, "prix_entree": float}}
    courbe_capital = []
    trades_clos = []

    for d in dates_triees:
        # 1. Gestion des sorties du jour
        for tk in list(positions.keys()):
            if d in signaux_dict[tk].index:
                row = signaux_dict[tk].loc[d]
                if row["signal"] == -1 or row["position_simulee"] == 0:
                    prix_sortie = float(row["close"])
                    pos = positions.pop(tk)
                    montant_brut = pos["actions"] * prix_sortie
                    frais = montant_brut * (frais_pct / 2)
                    cash += (montant_brut - frais)
                    rend = (prix_sortie / pos["prix_entree"]) - 1 - frais_pct
                    trades_clos.append({"Date_Sortie": d, "Ticker": tk, "Entree": round(pos["prix_entree"], 2), "Sortie": round(prix_sortie, 2), "Rendement_Pct": round(rend * 100, 2)})

        # 2. Gestion des entrées du jour (classées par meilleure Proba IA)
        candidats = []
        for tk, df_w in signaux_dict.items():
            if tk not in positions and d in df_w.index:
                row = df_w.loc[d]
                if row["signal"] == 1:
                    candidats.append((float(row["proba_ia"]), tk, float(row["close"])))
        candidats.sort(reverse=True)

        for prob, tk, prix_in in candidats:
            if len(positions) < max_lignes and cash > 200:
                slots_libres = max_lignes - len(positions)
                budget = (cash / slots_libres) * 0.98
                nb_act = int(budget // prix_in)
                if nb_act >= 1:
                    cout = nb_act * prix_in
                    frais = cout * (frais_pct / 2)
                    if cash >= cout + frais:
                        cash -= (cout + frais)
                        positions[tk] = {"actions": nb_act, "prix_entree": prix_in}

        # 3. Valorisation totale du portefeuille ce jour
        val_titres = 0.0
        for tk, pos in positions.items():
            if d in signaux_dict[tk].index:
                val_titres += pos["actions"] * float(signaux_dict[tk].loc[d]["close"])
            else:
                val_titres += pos["actions"] * pos["prix_entree"]
        courbe_capital.append({"Date": d, "Capital_PEA": round(cash + val_titres, 2)})

    df_cap = pd.DataFrame(courbe_capital)
    cap_fin = df_cap["Capital_PEA"].iloc[-1] if len(df_cap) > 0 else capital_init
    perf_tot = (cap_fin / capital_init) - 1
    df_tr = pd.DataFrame(trades_clos)
    wr = float((df_tr["Rendement_Pct"] > 0).mean()) if len(df_tr) > 0 else 0.0
    return df_cap, {"perf": perf_tot, "capital_final": cap_fin, "nb_trades": len(df_tr), "win_rate": wr, "journal": df_tr}
def evaluer_strategie(df_t, frais_pct):
    wf = df_t.dropna(subset=["proba_ia"]).copy()
    wf["ret_marche"] = wf["close"].pct_change().fillna(0)
    wf["pos"] = wf["position_simulee"].shift(1).fillna(0)
    wf["ret_net"] = (wf["pos"] * wf["ret_marche"]) - (wf["pos"].diff().abs().fillna(0) * (frais_pct / 2))
    perf = float((1 + wf["ret_net"]).prod() - 1)
    trades = wf[wf["pos"] != 0]
    nb_trades = int((wf["signal"] == 1).sum())
    win_rate = float((trades["ret_net"] > 0).mean()) if len(trades) > 0 else 0.0
    gains = trades[trades["ret_net"] > 0]["ret_net"].sum()
    pertes = abs(trades[trades["ret_net"] < 0]["ret_net"].sum())
    profit_factor = float(gains / pertes) if pertes > 0 else (2.0 if gains > 0 else 0.0)
    score = (-50.0 + nb_trades) if nb_trades < 4 else ((perf * 100.0) + (win_rate * 45.0) + (min(profit_factor, 4.0) * 10.0))
    return perf, win_rate, nb_trades, profit_factor, score

def auto_optimiser_ia(df_raw, cle_actif, api_fmp="", options=None, frais_pct=0.004):
    if options is None:
        options = {}
    top3_precedent = charger_top3(cle_actif)
    historique_essais, candidats_valides = [], []

    grilles_p1 = [
        {"horizon": 5, "seuil": 0.56, "mult_atr": 1.2, "mult_sl": 1.5, "mult_tp": 2.8, "ema_f": 2, "ema_s": 12, "max_depth": 3},
        {"horizon": 6, "seuil": 0.58, "mult_atr": 1.5, "mult_sl": 1.8, "mult_tp": 3.2, "ema_f": 2, "ema_s": 12, "max_depth": 3},
        {"horizon": 7, "seuil": 0.60, "mult_atr": 1.8, "mult_sl": 2.0, "mult_tp": 3.8, "ema_f": 3, "ema_s": 15, "max_depth": 3},
        {"horizon": 5, "seuil": 0.62, "mult_atr": 1.4, "mult_sl": 1.5, "mult_tp": 3.5, "ema_f": 2, "ema_s": 10, "max_depth": 2},
        {"horizon": 8, "seuil": 0.58, "mult_atr": 2.0, "mult_sl": 2.2, "mult_tp": 4.2, "ema_f": 4, "ema_s": 20, "max_depth": 3},
        {"horizon": 6, "seuil": 0.64, "mult_atr": 1.6, "mult_sl": 2.0, "mult_tp": 4.0, "ema_f": 3, "ema_s": 14, "max_depth": 2},
        {"horizon": 9, "seuil": 0.57, "mult_atr": 2.0, "mult_sl": 2.5, "mult_tp": 4.8, "ema_f": 5, "ema_s": 25, "max_depth": 3},
        {"horizon": 4, "seuil": 0.60, "mult_atr": 1.1, "mult_sl": 1.5, "mult_tp": 2.6, "ema_f": 2, "ema_s": 9, "max_depth": 3},
    ]
    if top3_precedent:
        b = top3_precedent[0]
        grilles_p1.insert(0, {"horizon": b["horizon"], "seuil": b["seuil"], "mult_atr": b["mult_atr"], "mult_sl": b["mult_sl"], "mult_tp": b["mult_tp"], "ema_f": b.get("ema_f", 2), "ema_s": b.get("ema_s", 12), "max_depth": b.get("max_depth", 3)})

    meilleur_p1, best_sc_p1 = grilles_p1[0], -999.0

    def tester_grille(liste_cfg, passe_nom):
        nonlocal meilleur_p1, best_sc_p1
        for cfg in liste_cfg:
            opt_test = options.copy()
            opt_test.update({"TRAIN_MULTI_ACTIONS": False, "MODE_EXTREMUMS": True, "MULT_ATR": cfg["mult_atr"], "MULT_SL": cfg["mult_sl"], "MULT_TP": cfg["mult_tp"], "EMA_FAST": cfg["ema_f"], "EMA_SLOW": cfg["ema_s"], "MAX_DEPTH": cfg["max_depth"]})
            df_t, _, _ = executer_pipeline_ia(df_raw, api_fmp, horizon=cfg["horizon"], seuil=cfg["seuil"], options=opt_test)
            perf, wr, nb_tr, pf, sc = evaluer_strategie(df_t, frais_pct)
            if sc > best_sc_p1:
                best_sc_p1, meilleur_p1 = sc, cfg
            est_fige = (wr > 0.55) and (perf > 0) and (nb_tr >= 4)
            statut = "🔒 FIGE (>55%)" if est_fige else ("<4 trades" if nb_tr < 4 else "Rejete")
            historique_essais.append({"Passe": passe_nom, "H/Seuil": f"{cfg['horizon']}j / {int(cfg['seuil']*100)}%", "SL/TP": f"{cfg['mult_sl']}/{cfg['mult_tp']}", "Trades": nb_tr, "Win Rate": f"{wr:.1%}", "PF": f"{pf:.2f}", "Rendement": f"{perf:+.2%}", "Statut": statut})
            if est_fige or (sc > 0 and nb_tr >= 4):
                candidats_valides.append({"label": f"WR {wr:.1%} | Perf {perf:+.1%} | {nb_tr} tr (H:{cfg['horizon']}j)", "horizon": cfg["horizon"], "seuil": cfg["seuil"], "mult_atr": cfg["mult_atr"], "mult_sl": cfg["mult_sl"], "mult_tp": cfg["mult_tp"], "ema_f": cfg["ema_f"], "ema_s": cfg["ema_s"], "max_depth": cfg["max_depth"], "win_rate": round(wr * 100, 1), "perf": round(perf * 100, 2), "score": round(sc, 2)})

    tester_grille(grilles_p1, "1-Exploration")
    grilles_p2 = [
        {**meilleur_p1, "seuil": min(0.82, round(meilleur_p1["seuil"] + 0.02, 2))},
        {**meilleur_p1, "seuil": max(0.52, round(meilleur_p1["seuil"] - 0.02, 2))},
        {**meilleur_p1, "mult_tp": round(meilleur_p1["mult_tp"] + 0.5, 1)},
        {**meilleur_p1, "mult_sl": max(1.0, round(meilleur_p1["mult_sl"] - 0.3, 1))},
    ]
    tester_grille(grilles_p2, "2-Raffinement")

    top3_final = sauvegarder_top3(cle_actif, candidats_valides)
    meilleur = top3_final[0] if top3_final else meilleur_p1
    opt_best = options.copy()
    opt_best.update({"MODE_EXTREMUMS": True, "MULT_ATR": meilleur["mult_atr"], "MULT_SL": meilleur["mult_sl"], "MULT_TP": meilleur["mult_tp"], "EMA_FAST": meilleur.get("ema_f", 2), "EMA_SLOW": meilleur.get("ema_s", 12), "MAX_DEPTH": meilleur.get("max_depth", 3)})
    df_best, proba_best, cac_best = executer_pipeline_ia(df_raw, api_fmp, horizon=meilleur["horizon"], seuil=meilleur["seuil"], options=opt_best)
    return df_best, proba_best, cac_best, top3_final, pd.DataFrame(historique_essais)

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
