import os
import time, math, joblib, requests
import numpy as np
import pandas as pd
from datetime import datetime
from fastapi import FastAPI, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

LIVE_URL = "https://api.norsk-tipping.no/PoolGamesSportInfo/v1/api/tipping/live-info"

HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
    "Origin": "https://www.norsk-tipping.no",
    "Referer": "https://www.norsk-tipping.no/",
}

# ---- Last modeller (må finnes lokalt) ----
bundle = joblib.load("tipping_artifacts/models.joblib")
jackpot_model = bundle["jackpot_model"]
q05_model = bundle["q05_model"]
q50_model = bundle["q50_model"]
q95_model = bundle["q95_model"]
feat_cols = bundle["feature_columns"]

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # stram inn senere
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache for å unngå å kalle API hele tiden
_cache = {"ts": 0.0, "data": None}
CACHE_TTL = 30  # sek

# Timeout mot Norsk Tipping (kort for å unngå evig "spinner")
API_TIMEOUT_SEC = 5

# ------------------ hjelpefunksjoner ------------------

def day_group_from_dt(dt: datetime) -> str:
    wd = dt.weekday()
    return "lørdag" if wd == 5 else "søndag" if wd == 6 else "midtuke"

def entropy3(h: float, u: float, b: float) -> float:
    eps = 1e-12
    p = np.clip(np.array([h, u, b], dtype=float), eps, 1.0)
    return float(-(p * np.log(p)).sum())

def features_from_peoples_and_picks(peoples12, picks12):
    p_pick = []
    fav_count = 0
    entropies = []
    spreads = []

    for i in range(12):
        h = peoples12[i]["home"] / 100.0
        u = peoples12[i]["draw"] / 100.0
        b = peoples12[i]["away"] / 100.0

        entropies.append(entropy3(h, u, b))
        spreads.append(max(h, u, b) - min(h, u, b))

        pk = picks12[i]
        p = {"H": h, "U": u, "B": b}[pk]
        p_pick.append(p)

        if p == max(h, u, b):
            fav_count += 1

    p_pick = np.array(p_pick, dtype=float)
    p_sorted = np.sort(p_pick)
    logF = float(np.log(np.clip(p_pick, 1e-12, 1.0)).sum())

    return {
        "logF": logF,
        "neg_logF": -logF,
        "min_p": float(p_sorted[0]),
        "p2": float(p_sorted[1]),
        "p3": float(p_sorted[2]),
        "mean_p": float(p_pick.mean()),
        "std_p": float(p_pick.std(ddof=0)),
        "count_lt_10": int((p_pick < 0.10).sum()),
        "count_lt_15": int((p_pick < 0.15).sum()),
        "count_lt_20": int((p_pick < 0.20).sum()),
        "count_gt_60": int((p_pick > 0.60).sum()),
        "fav_count": int(fav_count),
        "mean_entropy": float(np.mean(entropies)),
        "mean_spread": float(np.mean(spreads)),
    }

def team_name(team_obj) -> str:
    """Robust lagnavn: prøv flere felter, ellers fallback."""
    if not isinstance(team_obj, dict):
        return str(team_obj)

    for k in ["name", "webName", "displayName", "shortName", "mobileName", "teletextName", "retailerName", "acronymName", "abbreviation"]:
        v = team_obj.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()

    return str(team_obj)

def fetch_live_cached() -> dict:
    """Henter live, med cache og tydelig feilhåndtering."""
    now = time.time()
    if _cache["data"] is not None and (now - _cache["ts"] < CACHE_TTL):
        return _cache["data"]

    try:
        r = requests.get(LIVE_URL, headers=HEADERS, timeout=API_TIMEOUT_SEC)
        r.raise_for_status()
    except requests.exceptions.Timeout:
        raise RuntimeError(f"Timeout mot Norsk Tipping (>{API_TIMEOUT_SEC}s). Jobbnett/proxy kan blokkere.")
    except requests.exceptions.SSLError as e:
        raise RuntimeError(f"SSL-feil mot Norsk Tipping (proxy/sertifikat?): {e}")
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Nettverksfeil mot Norsk Tipping: {e}")

    try:
        live = r.json()
    except Exception:
        # Hvis API returnerer HTML/blokk-side, vis litt av teksten
        txt = (r.text or "")[:500]
        raise RuntimeError(f"Respons var ikke JSON. Status={r.status_code}. Første 500 tegn:\n{txt}")

    # Finn game robust
    try:
        game = live["gameDays"][0]["game"]
    except Exception:
        raise RuntimeError(f"Uventet JSON-struktur. Toppnøkler: {list(live.keys())}")

    try:
        peoples = game["tips"]["fullTime"]["peoples"]
        sale_stop = game["sales"]["fullTime"]["saleStopDate"]
        sale_amount = float(game["sales"]["fullTime"]["saleAmount"]["amount"])
    except Exception as e:
        raise RuntimeError(f"Mangler forventede felt i game (tips/sales). {type(e).__name__}: {e}")

    sale_stop_dt = datetime.fromisoformat(sale_stop)
    day_group = day_group_from_dt(sale_stop_dt)

    matches_raw = game.get("matches", [])
    matches = []
    for idx, m in enumerate(matches_raw):
        teams = m.get("teams", {})
        home_obj = teams.get("home", {})
        away_obj = teams.get("away", {})

        home = team_name(home_obj)
        away = team_name(away_obj)

        # peoples er indeksbasert (0..11). Hvis noe er off, fail med tydelig melding.
        if idx >= len(peoples):
            raise RuntimeError(f"peoples har lengde {len(peoples)} men matches har >= {idx+1}")

        p = peoples[idx]
        matches.append({
            "id": idx + 1,
            "home": home,
            "away": away,
            "h": p["home"] / 100.0,
            "u": p["draw"] / 100.0,
            "b": p["away"] / 100.0,
        })

    data = {
        "saleStop": sale_stop,
        "saleAmount": sale_amount,
        "dayGroup": day_group,
        "peoples": peoples,
        "matches": matches,
    }

    _cache["ts"] = now
    _cache["data"] = data
    return data

# ------------------ API-endepunkter ------------------

@app.get("/health")
def health():
    # svarer alltid umiddelbart
    return {"ok": True, "ts": time.time()}

@app.get("/coupon")
def coupon():
    d = fetch_live_cached()
    return {
        "saleStop": d["saleStop"],
        "saleAmount": d["saleAmount"],
        "dayGroup": d["dayGroup"],
        "matches": d["matches"],
    }

class PredictIn(BaseModel):
    picks: list[str]  # 12 x H/U/B

@app.post("/predict")
def predict(inp: PredictIn):
    picks = [p.strip().upper() for p in inp.picks]
    if len(picks) != 12 or any(p not in {"H", "U", "B"} for p in picks):
        raise HTTPException(400, "picks må være 12 verdier av H/U/B")

    d = fetch_live_cached()

    feats = features_from_peoples_and_picks(d["peoples"], picks)
    feats["day_group"] = d["dayGroup"]
    feats["log_sale_amount"] = math.log(d["saleAmount"])
    feats["sale_amount"] = d["saleAmount"]

    X = pd.DataFrame([feats])
    X = pd.get_dummies(X, columns=["day_group"], drop_first=True)
    X = X.reindex(columns=feat_cols, fill_value=0)

    p_j = float(jackpot_model.predict_proba(X)[0, 1])

    if p_j >= 0.5:
        return {"pJackpot": p_j, "jackpotLikely": True, "logF": feats["logF"]}

    p05 = float(np.exp(q05_model.predict(X)[0]))
    p50 = float(np.exp(q50_model.predict(X)[0]))
    p95 = float(np.exp(q95_model.predict(X)[0]))

    p05 = min(p05, p50)
    p95 = max(p95, p50)

    return {
        "pJackpot": p_j,
        "jackpotLikely": False,
        "p05": round(p05),
        "p50": round(p50),
        "p95": round(p95),
        "halfWidth": round((p95 - p05) / 2.0),
        "logF": feats["logF"],
    }

# ------------------ En enkel "ryddig" HTML-side ------------------

@app.get("/", response_class=HTMLResponse)
def home():
    try:
        d = fetch_live_cached()
    except Exception as e:
        # Viser feilen i nettleser (viktig når ting spinner)
        return f"""
        <h2>Feil ved henting av live-kupong</h2>
        <p>Dette betyr at PC-en din ikke fikk hentet data fra Norsk Tipping innen {API_TIMEOUT_SEC}s.</p>
        <pre>{type(e).__name__}: {e}</pre>
        <p>Test gjerne <a href="/health">/health</a> (skal være ok) og <a href="/coupon">/coupon</a>.</p>
        """

    # Bygg enkel HTML
    rows = ""
    for m in d["matches"]:
        rows += f"""
        <tr>
          <td style="width:32px;">{m["id"]}</td>
          <td>{m["home"]} – {m["away"]}</td>
          <td style="text-align:center;">
            <label><input type="radio" name="m{m["id"]}" value="H" required> H ({int(m["h"]*100)}%)</label>
          </td>
          <td style="text-align:center;">
            <label><input type="radio" name="m{m["id"]}" value="U"> U ({int(m["u"]*100)}%)</label>
          </td>
          <td style="text-align:center;">
            <label><input type="radio" name="m{m["id"]}" value="B"> B ({int(m["b"]*100)}%)</label>
          </td>
        </tr>
        """

    return f"""
    <html>
    <head>
      <meta charset="utf-8" />
      <title>Tipping-estimator</title>
      <style>
        body {{ font-family: system-ui, Arial; margin: 24px; max-width: 980px; }}
        .card {{ border: 1px solid #ddd; border-radius: 10px; padding: 16px; }}
        table {{ width: 100%; border-collapse: collapse; }}
        th, td {{ padding: 10px; border-bottom: 1px solid #eee; vertical-align: top; }}
        th {{ text-align: left; }}
        .meta {{ color: #555; }}
        button {{ padding: 10px 14px; border-radius: 10px; border: 1px solid #ccc; cursor: pointer; }}
        button:hover {{ background: #f3f3f3; }}
      </style>
    </head>
    <body>
      <h2>Tipping-estimator</h2>
      <div class="meta">
        Spillefrist: <b>{d["saleStop"]}</b> · Day-group: <b>{d["dayGroup"]}</b> · Omsetning (live): <b>{d["saleAmount"]:,.0f} NOK</b>
      </div>

      <div class="card" style="margin-top:16px;">
        <form method="post" action="/predict_form">
          <table>
            <thead>
              <tr>
                <th>#</th><th>Kamp</th><th>H</th><th>U</th><th>B</th>
              </tr>
            </thead>
            <tbody>
              {rows}
            </tbody>
          </table>
          <div style="margin-top:14px;">
            <button type="submit">Beregn premie</button>
          </div>
        </form>
      </div>

      <div class="meta" style="margin-top:14px;">
        Tips: hvis denne siden feiler/henger på jobbnett, test <a href="/health">/health</a>.
      </div>
    </body>
    </html>
    """

@app.post("/predict_form", response_class=HTMLResponse)
def predict_form(
    m1: str = Form(...), m2: str = Form(...), m3: str = Form(...),
    m4: str = Form(...), m5: str = Form(...), m6: str = Form(...),
    m7: str = Form(...), m8: str = Form(...), m9: str = Form(...),
    m10: str = Form(...), m11: str = Form(...), m12: str = Form(...)
):
    picks = [m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12]

    try:
        d = fetch_live_cached()
    except Exception as e:
        return f"<h2>Feil ved henting av live før beregning</h2><pre>{type(e).__name__}: {e}</pre><a href='/'>Tilbake</a>"

    feats = features_from_peoples_and_picks(d["peoples"], picks)
    feats["day_group"] = d["dayGroup"]
    feats["log_sale_amount"] = math.log(d["saleAmount"])
    feats["sale_amount"] = d["saleAmount"]

    X = pd.DataFrame([feats])
    X = pd.get_dummies(X, columns=["day_group"], drop_first=True)
    X = X.reindex(columns=feat_cols, fill_value=0)

    p_j = float(jackpot_model.predict_proba(X)[0, 1])

    if p_j >= 0.5:
        body = f"<h2>Jackpot mest sannsynlig</h2><p>p(jackpot)={p_j:.2f} · logF={feats['logF']:.2f}</p>"
    else:
        p05 = float(np.exp(q05_model.predict(X)[0]))
        p50 = float(np.exp(q50_model.predict(X)[0]))
        p95 = float(np.exp(q95_model.predict(X)[0]))
        p05 = min(p05, p50)
        p95 = max(p95, p50)
        half = (p95 - p05) / 2.0
        body = f"""
        <h2>Estimert premie</h2>
        <p><b>{p50:,.0f} NOK</b> (≈ ±{half:,.0f})</p>
        <p>Intervall: [{p05:,.0f}, {p95:,.0f}] · p(jackpot)={p_j:.2f} · logF={feats['logF']:.2f}</p>
        """

    return f"""
    <html><head><meta charset="utf-8"><title>Resultat</title></head>
    <body style="font-family:system-ui,Arial;margin:24px;max-width:900px;">
      {body}
      <p><a href="/">Tilbake til kupong</a></p>
    </body></html>
    """


