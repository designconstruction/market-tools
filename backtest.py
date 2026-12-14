import os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
from coindcx import Client

TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

TOP_N = 50
DAYS = {"15m": 30, "1h": 90}
RES = {"15m": ("15", 15), "1h": ("60", 60)}
MAX_HOLD = {"15m": 96, "1h": 48}      # candles before a forced exit (24h / 48h)
FEE_PCT = 0.10                         # assumed round-trip fee + slippage, % of price
SLS = [1.0, 1.5, 2.0, 3.0]             # stop loss %
RRS = [1.5, 2.0, 3.0, 4.0]             # reward:risk (TP = SL x RR)
ADXS = [20, 25, 30]
MIN_TRADES = 40
WORKERS = 5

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
    for c in ["open", "high", "low", "close"]:
        df[c] = df[c].astype(float)
    return df.iloc[:-1]        # drop the unfinished candle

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
    e = o[i + 1]                         # market entry at the next candle open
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
                pct = -s; break          # both hit in one candle counts as a loss
            if h[j] >= tp_p:
                pct = tp; break
        else:
            if h[j] >= sl_p:
                pct = -s; break
            if l[j] <= tp_p:
                pct = tp; break
    if pct is None:
        pct = (c[end] - e) / e * 100 * side
    return (pct - FEE_PCT) / s           # result in R

def run_pair(job):
    pair, label = job
    out = []
    try:
        df = fetch(pair, label)
        if df is None or len(df) < 120:
            return out
        df["ema"] = df["close"].ewm(span=50, adjust=False).mean()
        df["ma"] = df["close"].rolling(50).mean()
        add_adx(df)
        o, h, l, c = (df[k].values for k in ["open", "high", "low", "close"])
        ema, ma, adx, tm = df["ema"].values, df["ma"].values, df["adx"].values, df["time"].values
        for i in range(61, len(df) - 2):
            if ema[i - 1] <= ma[i - 1] and ema[i] > ma[i]:
                side = 1
            elif ema[i - 1] >= ma[i - 1] and ema[i] < ma[i]:
                side = -1
            else:
                continue
            for s in SLS:
                for rr in RRS:
                    r = simulate(o, h, l, c, i, side, s, rr, MAX_HOLD[label])
                    out.append((pair, label, side, int(tm[i]), float(adx[i]), s, rr, r))
    except Exception as ex:
        print(pair, label, "error:", ex)
    return out

pairs = top_pairs()
print("pairs:", len(pairs))
jobs = [(p, lb) for p in pairs for lb in ("15m", "1h")]
records = []
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    for out in ex.map(run_pair, jobs):
        records += out
print("records:", len(records))

df = pd.DataFrame(records, columns=["pair", "tf", "side", "time", "adx", "sl", "rr", "R"])
df.to_csv("raw_trades.csv", index=False)

rows = []
for tf in ("15m", "1h"):
    d_tf = df[df.tf == tf]
    if d_tf.empty:
        continue
    cut = d_tf["time"].quantile(0.7)
    for a in ADXS:
        for s in SLS:
            for rr in RRS:
                d = d_tf[(d_tf.adx >= a) & (d_tf.sl == s) & (d_tf.rr == rr)]
                if len(d) < MIN_TRADES:
                    continue
                oos = d[d.time >= cut]
                rows.append(dict(tf=tf, adx_min=a, sl=s, rr=rr, trades=len(d),
                                 win_pct=round((d.R > 0).mean() * 100, 1),
                                 avg_R=round(d.R.mean(), 3), total_R=round(d.R.sum(), 1),
                                 oos_trades=len(oos),
                                 oos_avg_R=round(oos.R.mean(), 3) if len(oos) else None))
res = pd.DataFrame(rows)
res.to_csv("results.csv", index=False)

lines = [f"BACKTEST (top {TOP_N} coins, fee {FEE_PCT}%, entry next open)",
         "avgR = average result per trade in R (1R = stop loss). oos = last 30% of the period."]
for tf in ("15m", "1h"):
    t = res[(res.tf == tf)]
    if t.empty:
        lines.append(f"\n{tf}: not enough trades")
        continue
    base = t[(t.adx_min == 20) & (t.sl == 2.0) & (t.rr == 3.0)]
    lines.append(f"\n{tf} CURRENT (ADX20 SL2 RR3):")
    for _, r in base.iterrows():
        lines.append(f"  n={r.trades} win={r.win_pct}% avgR={r.avg_R} oos={r.oos_avg_R}")
    lines.append(f"{tf} BEST 5 by out-of-sample avgR:")
    best = t[t.oos_trades >= 15].sort_values("oos_avg_R", ascending=False).head(5)
    for _, r in best.iterrows():
        lines.append(f"  ADX{int(r.adx_min)} SL{r.sl} RR{r.rr} n={r.trades} win={r.win_pct}% avgR={r.avg_R} oos={r.oos_avg_R}")
msg = "\n".join(lines)
print(msg)
send(msg[:4000])
