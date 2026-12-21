import os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
from coindcx import Client

TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

TOP_N = 50
DAYS = 365
SL = 3.0                       # initial stop %, also 1R
FEES = [0.10, 0.20]            # round-trip fee + slippage, % of price
MAXHOLD = {"1h": 72, "4h": 30}
FLIP_CAP = 300
ADX_MIN = 20
MIN_N = 30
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

def fetch_1h(pair):
    now = int(time.time())
    start = now - DAYS * 86400
    chunk = 3600 * 300
    rows, t, empty = [], now, 0
    while t > start:
        f = t - chunk
        got = None
        for _ in range(3):
            try:
                got = client.get_futures_candles(pair, f, t, "60")["data"]
                break
            except Exception:
                time.sleep(2)
        if got:
            rows += got
            empty = 0
        else:
            empty += 1
            if empty >= 3:
                break
        t = f
    if not rows:
        return None
    df = pd.DataFrame(rows).drop_duplicates("time").sort_values("time").reset_index(drop=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    tmax = float(df["time"].max())
    unit = "ms" if tmax > 1e11 else "s"
    df["dt"] = pd.to_datetime(df["time"].astype("int64"), unit=unit)
    return df.iloc[:-1].reset_index(drop=True)

def to_4h(df):
    g = df.set_index("dt").resample("4h")
    out = g.agg({"open": "first", "high": "max", "low": "min",
                 "close": "last", "volume": "sum", "time": "first"})
    out["cnt"] = g["close"].count()
    out = out[out["cnt"] == 4].drop(columns="cnt").reset_index(drop=True)
    return out.iloc[:-1].reset_index(drop=True)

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

def prep(df):
    df["ema"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ma"] = df["close"].rolling(50).mean()
    add_adx(df)
    return df

def fixed(o, h, l, c, i, side, s, rr, maxhold):
    n = len(o)
    e = o[i + 1]
    tp = s * rr
    end = min(i + 1 + maxhold, n - 1)
    if side == 1:
        sl_p, tp_p = e * (1 - s / 100), e * (1 + tp / 100)
        for j in range(i + 1, end + 1):
            if l[j] <= sl_p:
                return (min(sl_p, o[j]) - e) / e * 100
            if h[j] >= tp_p:
                return tp
    else:
        sl_p, tp_p = e * (1 + s / 100), e * (1 - tp / 100)
        for j in range(i + 1, end + 1):
            if h[j] >= sl_p:
                return (e - max(sl_p, o[j])) / e * 100
            if l[j] <= tp_p:
                return tp
    return side * (c[end] - e) / e * 100

def trail(o, h, l, c, i, side, s, t, maxhold):
    n = len(o)
    e = o[i + 1]
    end = min(i + 1 + maxhold, n - 1)
    if side == 1:
        stop, ext = e * (1 - s / 100), e
        for j in range(i + 1, end + 1):
            if l[j] <= stop:
                return (min(stop, o[j]) - e) / e * 100
            ext = max(ext, h[j])
            stop = max(stop, ext * (1 - t / 100))
    else:
        stop, ext = e * (1 + s / 100), e
        for j in range(i + 1, end + 1):
            if h[j] >= stop:
                return (e - max(stop, o[j])) / e * 100
            ext = min(ext, l[j])
            stop = min(stop, ext * (1 + t / 100))
    return side * (c[end] - e) / e * 100

def flip(o, h, l, c, i, side, s, k):
    n = len(o)
    e = o[i + 1]
    last = min(k, i + FLIP_CAP, n - 1)
    if side == 1:
        sl_p = e * (1 - s / 100)
        for j in range(i + 1, last + 1):
            if l[j] <= sl_p:
                return (min(sl_p, o[j]) - e) / e * 100
    else:
        sl_p = e * (1 + s / 100)
        for j in range(i + 1, last + 1):
            if h[j] >= sl_p:
                return (e - max(sl_p, o[j])) / e * 100
    if k <= i + FLIP_CAP and k + 1 <= n - 1:
        x = o[k + 1]
    else:
        x = c[last]
    return side * (x - e) / e * 100

def run_pair(pair):
    out = []
    try:
        d1 = fetch_1h(pair)
        if d1 is None or len(d1) < 500:
            return out
        for tf, df in (("1h", d1), ("4h", to_4h(d1))):
            if len(df) < 300:
                continue
            df = prep(df.copy())
            o, h, l, c = (df[k].values for k in ["open", "high", "low", "close"])
            ema, ma, adx, tm = df["ema"].values, df["ma"].values, df["adx"].values, df["time"].values
            n = len(df)
            up = np.zeros(n, bool)
            dn = np.zeros(n, bool)
            up[1:] = (ema[:-1] <= ma[:-1]) & (ema[1:] > ma[1:])
            dn[1:] = (ema[:-1] >= ma[:-1]) & (ema[1:] < ma[1:])
            up_idx, dn_idx = np.flatnonzero(up), np.flatnonzero(dn)
            mh = MAXHOLD[tf]
            for i in range(200, n - 2):
                if up[i]:
                    side, opp = 1, dn_idx
                elif dn[i]:
                    side, opp = -1, up_idx
                else:
                    continue
                pos = np.searchsorted(opp, i, side="right")
                k = int(opp[pos]) if pos < len(opp) else n
                ts = float(tm[i])
                ts = ts / 1000 if ts > 1e11 else ts
                res = {
                    "fixed3R": fixed(o, h, l, c, i, side, SL, 3.0, mh),
                    "fixed2R": fixed(o, h, l, c, i, side, SL, 2.0, mh),
                    "trail3": trail(o, h, l, c, i, side, SL, 3.0, mh),
                    "trail6": trail(o, h, l, c, i, side, SL, 6.0, mh),
                    "flipexit": flip(o, h, l, c, i, side, SL, k),
                }
                for name, pct in res.items():
                    out.append((pair, tf, side, ts, float(adx[i]), name, pct / SL))
    except Exception as ex:
        print(pair, "error:", ex)
    return out

pairs = top_pairs()
print("pairs:", len(pairs))
records = []
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    for out in ex.map(run_pair, pairs):
        records += out
print("records:", len(records))

df = pd.DataFrame(records, columns=["pair", "tf", "side", "ts", "adx", "style", "Rg"])
df.to_csv("raw_trades.csv", index=False)

def net(d, fee):
    return d.Rg - fee / SL

lines = [f"BACKTEST 3 (top {TOP_N}, stop {SL}%, ADX>={ADX_MIN}, next-open entry)",
         "avgR +- 95% margin | f.20 = avgR at 0.20% fee | t1/t2/t3 = thirds of period | L/S = long/short"]
rows = []
for tf in ("1h", "4h"):
    d_tf = df[df.tf == tf]
    if d_tf.empty:
        lines.append(f"\n{tf}: no data")
        continue
    t0 = pd.to_datetime(d_tf.ts.min(), unit="s").date()
    t1 = pd.to_datetime(d_tf.ts.max(), unit="s").date()
    q1, q2 = d_tf.ts.quantile([1 / 3, 2 / 3])
    lines.append(f"\n{tf}: {d_tf.pair.nunique()} coins, {t0} to {t1}")
    variants = [(s, d_tf[(d_tf.style == s) & (d_tf.adx >= ADX_MIN)]) for s in
                ["fixed3R", "fixed2R", "trail3", "trail6", "flipexit"]]
    variants.append(("fixed3R noADX", d_tf[d_tf.style == "fixed3R"]))
    for name, d in variants:
        if len(d) < MIN_N:
            continue
        r1 = net(d, FEES[0])
        r2 = net(d, FEES[1])
        n = len(d)
        avg = r1.mean()
        m = 1.96 * r1.std() / np.sqrt(n)
        th = [net(d[(d.ts < q1)], FEES[0]).mean(),
              net(d[(d.ts >= q1) & (d.ts < q2)], FEES[0]).mean(),
              net(d[(d.ts >= q2)], FEES[0]).mean()]
        lg = net(d[d.side == 1], FEES[0]).mean()
        sh = net(d[d.side == -1], FEES[0]).mean()
        rows.append(dict(tf=tf, style=name, n=n, win=round((r1 > 0).mean() * 100, 1),
                         avgR=round(avg, 3), margin=round(m, 3), avgR_fee20=round(r2.mean(), 3),
                         t1=round(th[0], 3), t2=round(th[1], 3), t3=round(th[2], 3),
                         long=round(lg, 3), short=round(sh, 3)))
        lines.append(f"{name:<13} n={n} win={(r1 > 0).mean() * 100:.0f}% avgR={avg:+.3f}+-{m:.3f} "
                     f"f.20={r2.mean():+.3f} t={th[0]:+.2f}/{th[1]:+.2f}/{th[2]:+.2f} "
                     f"L={lg:+.2f} S={sh:+.2f}")
pd.DataFrame(rows).to_csv("results.csv", index=False)
msg = "\n".join(lines)
print(msg)
send(msg[:4000])
