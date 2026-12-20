from datetime import datetime
import os
from zoneinfo import ZoneInfo
from moteur_ia import charger_avec_cache, executer_pipeline_ia, mettre_a_jour_journal
import requests

CONFIG_IA = {
    "TRIPLE_BARRIER": True,
    "FILTRE_CAC40": True,
    "META_LABELING": False,
    "JOURNAL_CSV": True,
}

WATCHLIST = [
    "MC.PA",
    "TTE.PA",
    "AIR.PA",
    "SAN.PA",
    "OR.PA",
    "BNP.PA",
    "SU.PA",
    "AI.PA",
    "SAF.PA",
    "DG.PA",
    "CS.PA",
    "CAP.PA",
    "RMS.PA",
    "KER.PA",
    "ENGI.PA",
]
SEUIL_CONFIANCE = 0.62
HORIZON = 5

API_FMP = os.environ.get("API_FMP")
TG_TOKEN = os.environ.get("TG_TOKEN")
TG_CHAT_ID = os.environ.get("TG_CHAT_ID")


def envoyer_telegram(message):
  if TG_TOKEN and TG_CHAT_ID:
    domaine_tg = "api.telegram" + ".org"
    url = f"https://{domaine_tg}/bot{TG_TOKEN}/sendMessage"
    resp = requests.post(
        url,
        data={"chat_id": TG_CHAT_ID, "text": message, "parse_mode": "Markdown"},
        timeout=15,
    )
    if resp.status_code != 200:
      print(f"Erreur Telegram : {resp.text}")


if __name__ == "__main__":
  if not API_FMP:
    raise ValueError("La variable d'environnement API_FMP est manquante.")

  opportunites, alertes_journal = [], []
  cac_ok = True

  for ticker in WATCHLIST:
    df = charger_avec_cache(ticker, API_FMP)
    if df is not None and len(df) > 100:
      df_res, proba, cac_ok = executer_pipeline_ia(
          df, API_FMP, HORIZON, SEUIL_CONFIANCE, CONFIG_IA
      )
      dernier = df_res.iloc[-1]
      sl = dernier["close"] - 2 * dernier["ATR"]
      tp = dernier["close"] + 3 * dernier["ATR"]

      if proba >= SEUIL_CONFIANCE:
        opportunites.append((ticker, proba, dernier["close"], sl, tp))
        alertes_journal.append({
            "Ticker": ticker,
            "Prix": dernier["close"],
            "SL": sl,
            "TP": tp,
            "Proba": proba,
        })

  bilan_journal = ""
  if CONFIG_IA["JOURNAL_CSV"]:
    df_j = mettre_a_jour_journal(API_FMP, alertes_journal)
    clos = df_j[df_j["Statut"] != "EN COURS"]
    if len(clos) > 0:
      win_reel = (clos["Statut"] == "GAGNE (TP)").mean()
      bilan_journal = (
          f"\n📒 *Bilan Journal Réel :* `{win_reel:.1%}` de réussite sur"
          f" `{len(clos)}` trades clôturés."
      )

  date_str = datetime.now(ZoneInfo("Europe/Paris")).strftime("%d/%m/%Y")
  statut_cac = "🟢 Haussier" if cac_ok else "🔴 Baissier (Achats bloqués)"

  if opportunites:
    opportunites.sort(key=lambda x: x[1], reverse=True)
    lignes = [
        f"• *{t}* : `{p:.1%}` | Cours: `{c:.2f}€` | SL: `{s:.2f}€` | TP:"
        f" `{tp:.2f}€`"
        for t, p, c, s, tp in opportunites
    ]
    msg = (
        f"🚨 *Clôture Euronext ({date_str})*\nRégime Marché :"
        f" {statut_cac}\n\n"
        + "\n".join(lignes)
        + bilan_journal
    )
  else:
    msg = (
        f"ℹ️ *Clôture Euronext ({date_str})*\nRégime Marché :"
        f" {statut_cac}\nAucune opportunité au-dessus de"
        f" {SEUIL_CONFIANCE:.0%}."
        + bilan_journal
    )

  print(msg)
  envoyer_telegram(msg)
