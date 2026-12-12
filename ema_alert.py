import os, json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
from coindcx import Client

TOKEN = os.environ["TELEGRAM_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

TIMEFRAMES = {"15m": ("15", 15), "1h": ("60", 60)}
SL_PCT = 2.0
TP_PCT = 6.0
ADX_MIN = 20
TOP_N = 100
MAX_AWAY_PCT = 0.5                               # skip if price already moved this far from entry
MAX_AGE_SEC = {"15m": 20 * 60, "1h": 30 * 60}    # skip crossovers older than this
STATE_FILE = "state.json"
WORKERS = 5

client = Client()

def send(text):
    for attempt in range(4):
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                json={"chat_id": CHAT_ID, "text": text},
                timeout=15,
            )
            print("TELEGRAM:", r.status_code)
            if r.status_code == 200:
                break
            if r.status_code == 429:
                time.sleep(5)
        except Exception as e:
            print("TELEGRAM error:", e)
        time.sleep(3)
    time.sleep(1)

def all_pairs():
    try:
        items = client.get_active_instruments(["USDT"])
        pairs = [p for p in items if isinstance(p, str) and p.startswith("B-")]
        if pairs:
            return sorted(set(pairs))
    except Exception as ex:
        print("pair list error:", ex)
    return ["B-BTC_USDT", "B-ETH_USDT"]

def quote_volume(pair):
    try:
        to_t = int(time.time())
        raw = client.get_futures_candles(pair, to_t - 26 * 3600, to_t, "60")
        df = pd.DataFrame(raw["data"]).sort_values("time").tail(24)
        vol = (df["volume"].astype(float) * df["close"].astype(float)).sum()
        return pair, float(vol)
    except Exception:
        return pair, None

def top_pairs():
    pairs = all_pairs()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        results = list(ex.map(quote_volume, pairs))
    ranked = sorted([r for r in results if r[1] is not None],
                    key=lambda x: x[1], reverse=True)
    if len(ranked) < 20:
        print("volume ranking failed, using all pairs")
        return pairs
    chosen = [p for p, v in ranked[:TOP_N]]
    print("Top 5 by volume:", chosen[:5])
    return chosen

def add_adx(df, n=14):
    h, l, c = df["high"], df["low"], df["close"]
    up = h.diff()
    down = -l.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    df["adx"] = dx.ewm(alpha=1 / n, adjust=False).mean()

def get_df(pair, res, minutes):
    to_t = int(time.time())
    from_t = to_t - minutes * 60 * 300
    raw = client.get_futures_candles(pair, from_t, to_t, res)
    df = pd.DataFrame(raw["data"]).sort_values("time").reset_index(drop=True)
    for c in ["open", "high", "low", "close"]:
        df[c] = df[c].astype(float)
    df["ema"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ma"] = df["close"].rolling(50).mean()
    add_adx(df)
    now_price = float(df.iloc[-1]["close"])      # price of the unfinished candle
    return df.iloc[:-1], now_price

def process(job):
    pair, label, res, minutes, old_t = job
    try:
        df, now_price = get_df(pair, res, minutes)
        if len(df) < 60:
            return pair, label, None, []
        last_t = int(df.iloc[-1]["time"])
        if old_t is None:
            return pair, label, last_t, []
        name = pair.replace("B-", "").replace("_", "") + ".P"
        msgs = []
        for i in range(1, len(df)):
            prev, cur = df.iloc[i - 1], df.iloc[i]
            if int(cur["time"]) <= old_t:
                continue
            if not (cur["adx"] >= ADX_MIN):
                continue
            t = float(cur["time"])
            t = t / 1000 if t > 1e11 else t
            age = time.time() - (t + minutes * 60)   # seconds since the candle closed
            if age > MAX_AGE_SEC[label]:
                continue                              # too old, skip
            adx = f"{cur['adx']:.0f}"
            if prev["ema"] <= prev["ma"] and cur["ema"] > cur["ma"]:
                e = cur["high"]
                away = (now_price - e) / e * 100
                if abs(away) > MAX_AWAY_PCT:
                    continue                          # price already ran away
                msgs.append(f"🟢 LONG SIGNAL\n{name} | {label} | ADX {adx}\nEntry: {e:.6g}\n"
                            f"Now: {now_price:.6g} ({away:+.2f}%)\n"
                            f"SL: {e*(1-SL_PCT/100):.6g}\nTP: {e*(1+TP_PCT/100):.6g}")
            elif prev["ema"] >= prev["ma"] and cur["ema"] < cur["ma"]:
                e = cur["low"]
                away = (now_price - e) / e * 100
                if abs(away) > MAX_AWAY_PCT:
                    continue
                msgs.append(f"🔴 SHORT SIGNAL\n{name} | {label} | ADX {adx}\nEntry: {e:.6g}\n"
                            f"Now: {now_price:.6g} ({away:+.2f}%)\n"
                            f"SL: {e*(1+SL_PCT/100):.6g}\nTP: {e*(1-TP_PCT/100):.6g}")
        return pair, label, last_t, msgs
    except Exception as ex:
        print(pair, label, "error:", ex)
        return pair, label, None, []

first_run = not os.path.exists(STATE_FILE)
state = {} if first_run else json.load(open(STATE_FILE))

pairs = top_pairs()
print("Pairs checked:", len(pairs))

jobs = []
for pair in pairs:
    for label, (res, minutes) in TIMEFRAMES.items():
        jobs.append((pair, label, res, minutes, state.get(f"{pair}|{label}")))

signals = []
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    for pair, label, last_t, msgs in ex.map(process, jobs):
        if last_t is not None:
            state[f"{pair}|{label}"] = last_t
        signals.extend(msgs)

for i in range(0, len(signals), 8):
    send("\n\n".join(signals[i:i + 8]))

json.dump(state, open(STATE_FILE, "w"))
if first_run:
    send(f"✅ Cloud EMA50/MA50 alert bot is running ({len(pairs)} pairs)")
