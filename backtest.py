import os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
from coindcx import Client

TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

TOP_N = 50
DAYS = {"15m": 60, "1h": 180}
RES = {"15m": ("15", 15), "1h": ("60", 60)}
MAX_HOLD = {"15m": 96, "1h": 48}
FEE_PCT = 0.10          # assumed round-trip fee + slippage, % of price
SL, RR = 3.0, 3.0       # fixed for every variant
ADXS = [20, 30]
MIN_N = 30
WORKERS = 5
BTC = "B-BTC_USDT"

client = Client()

def send(text):
    if not TOKEN or not CHAT_ID:
        return
    for _ in range(4):
        try:
            r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                              json={"chat_id": CHAT_ID, "text": text}, timeout=15)
            if r.status_code == 200:
                return
        except Exception as e:
            print("telegram error:", e)
        time.sleep(3)

def all_pairs():
    items = client.get_active_instruments(["USDT"])
    return sorted(set(p for p in items if isinstance(p, str) and p.startswith("B-")))

def quote_volume(pair):
    try:
        to_t = int(time.time())
        raw = client.get_futures_candles(pair, to_t - 26 * 3600, to_t, "60")
        df = pd.DataFrame(raw["data"]).sort_values("time").tail(24)
        return pair, float((df["volume"].astype(float) * df["close"].astype(float)).sum())
    except Exception:
        return pair, None

def top_pairs():
    pairs = all_pairs()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        res = [r for r in ex.map(quote_volume, pairs) if r[1] is not None]
    res.sort(key=lambda x: x[1], reverse=True)
    return [p for p, v in res[:TOP_N]]

def fetch(pair, label):
    res, minutes = RES[label]
    now = int(time.time())
    start = now - DAYS[label] * 86400
    chunk = minutes * 60 * 300
    rows, t = [], now
    while t > start:
        f = t - chunk
        for _ in range(3):
            try:
                raw = client.get_futures_candles(pair, f, t, res)
                rows += raw["data"]
                break
            except Exception:
                time.sleep(2)
        t = f
    if not rows:
        return None
    df = pd.DataFrame(rows).drop_duplicates("time").sort_values("time").reset_index(drop=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df.iloc[:-1]

def add_adx(df, n=14):
    h, l, c = df["high"], df["low"], df["close"]
    up, down = h.diff(), -l.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr
    mdi = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    df["adx"] = dx.ewm(alpha=1 / n, adjust=False).mean()

def simulate(o, h, l, c, i, side, s, rr, maxhold):
    n = len(o)
    e = o[i + 1]
    tp = s * rr
    if side == 1:
        sl_p, tp_p = e * (1 - s / 100), e * (1 + tp / 100)
    else:
        sl_p, tp_p = e * (1 + s / 100), e * (1 - tp / 100)
    end = min(i + 1 + maxhold, n - 1)
    pct = None
    for j in range(i + 1, end + 1):
        if side == 1:
            if l[j] <= sl_p:
                pct = -s; break
            if h[j] >= tp_p:
                pct = tp; break
        else:
            if h[j] >= sl_p:
                pct = -s; break
            if l[j] <= tp_p:
                pct = tp; break
    if pct is None:
        pct = (c[end] - e) / e * 100 * side
    return (pct - FEE_PCT) / s

BTC_UP = {}

def run_pair(job):
    pair, label = job
    out = []
    try:
        df = fetch(pair, label)
        if df is None or len(df) < 300:
            return out
        df["ema"] = df["close"].ewm(span=50, adjust=False).mean()
        df["ma"] = df["close"].rolling(50).mean()
        df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()
        add_adx(df)
        df["btc_up"] = df["time"].map(BTC_UP[label])
        o, h, l, c, v = (df[k].values for k in ["open", "high", "low", "close", "volume"])
        ema, ma, adx, tm = df["ema"].values, df["ma"].values, df["adx"].values, df["time"].values
        e200, bu = df["ema200"].values, df["btc_up"].values
        for i in range(200, len(df) - 2):
            if ema[i - 1] <= ma[i - 1] and ema[i] > ma[i]:
                side = 1
            elif ema[i - 1] >= ma[i - 1] and ema[i] < ma[i]:
                side = -1
            else:
                continue
            trend = bool(c[i] > e200[i]) if side == 1 else bool(c[i] < e200[i])
            btc = bool(bu[i] == 1) if side == 1 else bool(bu[i] == 0)
            avgv = v[i - 20:i].mean()
            vol = bool(avgv > 0 and v[i] > 1.5 * avgv)
            r = simulate(o, h, l, c, i, side, SL, RR, MAX_HOLD[label])
            out.append((pair, label, side, int(tm[i]), float(adx[i]), trend, btc, vol, float(r)))
    except Exception as ex:
        print(pair, label, "error:", ex)
    return out

for lb in ("15m", "1h"):
    b = fetch(BTC, lb)
    b["btc_ema"] = b["close"].ewm(span=50, adjust=False).mean()
    b["up"] = (b["close"] > b["btc_ema"]).astype(float)
    BTC_UP[lb] = b.set_index("time")["up"]

pairs = top_pairs()
print("pairs:", len(pairs))
jobs = [(p, lb) for p in pairs for lb in ("15m", "1h")]
records = []
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    for out in ex.map(run_pair, jobs):
        records += out
print("records:", len(records))

df = pd.DataFrame(records, columns=["pair", "tf", "side", "time", "adx", "trend", "btc", "vol", "R"])
df.to_csv("raw_trades.csv", index=False)

VARIANTS = [("base", []), ("+trend200", ["trend"]), ("+btc", ["btc"]), ("+volume", ["vol"]),
            ("+trend+btc", ["trend", "btc"]), ("+all3", ["trend", "btc", "vol"])]

rows, lines = [], [f"BACKTEST 2 (top {TOP_N}, SL{SL} RR{RR}, fee {FEE_PCT}%, next-open entry)",
                   "avgR +- 95% margin | h1/h2 = avgR first/second half of period"]
for tf in ("15m", "1h"):
    d_tf = df[df.tf == tf]
    if d_tf.empty:
        lines.append(f"\n{tf}: no data")
        continue
    mid = d_tf["time"].quantile(0.5)
    b0 = d_tf[d_tf.adx >= 20]
    lines.append(f"\n{tf}: LONG avgR {b0[b0.side == 1].R.mean():+.3f} (n={len(b0[b0.side == 1])}) | "
                 f"SHORT avgR {b0[b0.side == -1].R.mean():+.3f} (n={len(b0[b0.side == -1])})")
    for a in ADXS:
        lines.append(f"{tf} ADX>={a}")
        for name, cols in VARIANTS:
            d = d_tf[d_tf.adx >= a]
            for cname in cols:
                d = d[d[cname]]
            n = len(d)
            if n < MIN_N:
                continue
            avg = d.R.mean()
            margin = 1.96 * d.R.std() / np.sqrt(n)
            h1 = d[d.time < mid].R.mean()
            h2 = d[d.time >= mid].R.mean()
            rows.append(dict(tf=tf, adx_min=a, variant=name, n=n, win_pct=round((d.R > 0).mean() * 100, 1),
                             avgR=round(avg, 3), margin=round(margin, 3), h1=round(h1, 3), h2=round(h2, 3)))
            lines.append(f" {name:<11} n={n} win={(d.R > 0).mean() * 100:.0f}% avgR={avg:+.3f}+-{margin:.3f} h1={h1:+.2f} h2={h2:+.2f}")
pd.DataFrame(rows).to_csv("results.csv", index=False)
msg = "\n".join(lines)
print(msg)
send(msg[:4000])
