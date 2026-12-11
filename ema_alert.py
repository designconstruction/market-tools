import os, json, time
import pandas as pd
import requests
from coindcx import Client

TOKEN = os.environ["TELEGRAM_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

PAIRS = ["B-BTC_USDT", "B-ETH_USDT"]    # add more, e.g. "B-SOL_USDT"
TIMEFRAMES = {"15m": ("15", 15), "1h": ("60", 60)}
SL_PCT = 2.0
TP_PCT = 6.0
STATE_FILE = "state.json"

client = Client()

def send(text):
    r = requests.post(
        f"https://api.telegram.org/bot{TOKEN}/sendMessage",
        json={"chat_id": CHAT_ID, "text": text},
        timeout=15,
    )
    print("TELEGRAM:", r.status_code, r.text)

send("🔧 test from GitHub")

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

first_run = not os.path.exists(STATE_FILE)
state = {} if first_run else json.load(open(STATE_FILE))

for pair in PAIRS:
    for label, (res, minutes) in TIMEFRAMES.items():
        try:
            df = get_df(pair, res, minutes)
            key = f"{pair}|{label}"
            last_t = int(df.iloc[-1]["time"])
            old_t = state.get(key)
            if old_t is None:
                state[key] = last_t      # first run: just record, no alert
                continue
            name = pair.replace("B-", "").replace("_", "") + ".P"
            for i in range(1, len(df)):
                prev, cur = df.iloc[i - 1], df.iloc[i]
                if int(cur["time"]) <= old_t:
                    continue
                if prev["ema"] <= prev["ma"] and cur["ema"] > cur["ma"]:
                    e = cur["high"]
                    send(f"🟢 LONG SIGNAL\n{name} | {label}\nEntry: {e:.4f}\n"
                         f"SL: {e*(1-SL_PCT/100):.4f}\nTP: {e*(1+TP_PCT/100):.4f}")
                elif prev["ema"] >= prev["ma"] and cur["ema"] < cur["ma"]:
                    e = cur["low"]
                    send(f"🔴 SHORT SIGNAL\n{name} | {label}\nEntry: {e:.4f}\n"
                         f"SL: {e*(1+SL_PCT/100):.4f}\nTP: {e*(1-TP_PCT/100):.4f}")
            state[key] = last_t
        except Exception as ex:
            print(pair, label, "error:", ex)

json.dump(state, open(STATE_FILE, "w"))
if first_run:
    send("✅ Cloud EMA50/MA50 alert bot is running")
