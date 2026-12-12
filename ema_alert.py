import os, json, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
from coindcx import Client

TOKEN = os.environ["TELEGRAM_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

TIMEFRAMES = {"15m": ("15", 15), "1h": ("60", 60)}
SL_PCT = 2.0
TP_PCT = 6.0
STATE_FILE = "state.json"
WORKERS = 5

client = Client()

def send(text):
    r = requests.post(
        f"https://api.telegram.org/bot{TOKEN}/sendMessage",
        json={"chat_id": CHAT_ID, "text": text},
        timeout=15,
    )
    print("TELEGRAM:", r.status_code)
    time.sleep(1)

def get_pairs():
    try:
        items = client.get_active_instruments(["USDT"])
        pairs = [p for p in items if isinstance(p, str) and p.startswith("B-")]
        if pairs:
            return sorted(set(pairs))
    except Exception as ex:
        print("pair list error:", ex)
    return ["B-BTC_USDT", "B-ETH_USDT"]

def get_df(pair, res, minutes):
    to_t = int(time.time())
    from_t = to_t - minutes * 60 * 300
    raw = client.get_futures_candles(pair, from_t, to_t, res)
    df = pd.DataFrame(raw["data"]).sort_values("time").reset_index(drop=True)
    for c in ["open", "high", "low", "close"]:
        df[c] = df[c].astype(float)
    df["ema"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ma"] = df["close"].rolling(50).mean()
    return df.iloc[:-1]   # drop the unfinished candle

def process(job):
    pair, label, res, minutes, old_t = job
    try:
        df = get_df(pair, res, minutes)
        if len(df) < 60:
            return pair, label, None, []
        last_t = int(df.iloc[-1]["time"])
        if old_t is None:
            return pair, label, last_t, []   # first sight: record only
        name = pair.replace("B-", "").replace("_", "") + ".P"
        msgs = []
        for i in range(1, len(df)):
            prev, cur = df.iloc[i - 1], df.iloc[i]
            if int(cur["time"]) <= old_t:
                continue
            if prev["ema"] <= prev["ma"] and cur["ema"] > cur["ma"]:
                e = cur["high"]
                msgs.append(f"🟢 LONG SIGNAL\n{name} | {label}\nEntry: {e:.6g}\n"
                            f"SL: {e*(1-SL_PCT/100):.6g}\nTP: {e*(1+TP_PCT/100):.6g}")
            elif prev["ema"] >= prev["ma"] and cur["ema"] < cur["ma"]:
                e = cur["low"]
                msgs.append(f"🔴 SHORT SIGNAL\n{name} | {label}\nEntry: {e:.6g}\n"
                            f"SL: {e*(1+SL_PCT/100):.6g}\nTP: {e*(1-TP_PCT/100):.6g}")
        return pair, label, last_t, msgs
    except Exception as ex:
        print(pair, label, "error:", ex)
        return pair, label, None, []

first_run = not os.path.exists(STATE_FILE)
state = {} if first_run else json.load(open(STATE_FILE))

pairs = get_pairs()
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
