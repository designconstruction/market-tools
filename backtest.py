import os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
from coindcx import Client

TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

TOP_N = 50
DAYS = {"1h": 365, "15m": 30}
SL = 2.0                         # stop loss %, also 1R
TPS = [2.0, 4.0, 6.0]            # TP1, TP2, TP3 in % (TP3 = your 6%)
WS = [1 / 3, 1 / 3, 1 / 3]       # share of the position closed at each target
TRAIL = 0.10                     # trailing stop distance, %
FEES = [0.0, 0.05, 0.10, 0.20]   # round-trip fee + slippage on the whole position, %
MAXHOLD = {"15m": 96, "1h": 72, "4h": 30}
HOR = [1, 3, 6, 12, 24]
SPECS = {"base": (50, 50), "e20s50": (20, 50), "e50s100": (50, 100), "e100s200": (100, 200)}
ADX_MIN = 20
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

def send_long(msg):
    buf = ""
    for ln in msg.split("\n"):
        if len(buf) + len(ln) + 1 > 3800:
            send(buf)
            buf = ""
        buf += ln + "\n"
    if buf.strip():
        send(buf)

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

def fetch(pair, res, minutes, days):
    now = int(time.time())
    start = now - days * 86400
    chunk = minutes * 60 * 300
    rows, t, empty = [], now, 0
    while t > start:
        f = t - chunk
        got = None
        for _ in range(3):
            try:
                got = client.get_futures_candles(pair, f, t, res)["data"]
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
    unit = "ms" if float(df["time"].max()) > 1e11 else "s"
    df["dt"] = pd.to_datetime(df["time"].astype("int64"), unit=unit)
    return df.iloc[:-1].reset_index(drop=True)

def to_4h(df):
    g = df.set_index("dt").resample("4h")
    out = g.agg({"open": "first", "high": "max", "low": "min",
                 "close": "last", "volume": "sum", "time": "first"})
    out["cnt"] = g["close"].count()
    out = out[out["cnt"] == 4].drop(columns="cnt").reset_index(drop=True)
    return out.iloc[:-1].reset_index(drop=True)

def add_adx_atr(df, n=14):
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
    df["atrp"] = atr / c * 100

def run_exit(o, h, l, c, k, side, sl, tps, ws, mode, trail, mh):
    """Total % result on the whole position, before fees.
    mode 0 = fixed stop, no trailing
    mode 1 = trailing stop active from entry
    mode 2 = trailing stop starts after TP1 is hit
    Stop is checked first in each candle (cautious). Trail uses the best price of PREVIOUS candles."""
    n = len(o)
    e = o[k]
    end = min(k + mh, n - 1)
    lg = side == 1
    stop = e * (1 - sl / 100) if lg else e * (1 + sl / 100)
    tpp = [e * (1 + t / 100) if lg else e * (1 - t / 100) for t in tps]
    done, rem, total = 0, 1.0, 0.0
    ext = e
    trail_on = (mode == 1)
    for j in range(k, end + 1):
        if trail_on:
            ts = ext * (1 - trail / 100) if lg else ext * (1 + trail / 100)
            stop = max(stop, ts) if lg else min(stop, ts)
        if lg and l[j] <= stop:
            px = min(stop, o[j])
            total += rem * (px - e) / e * 100
            rem = 0.0
            break
        if (not lg) and h[j] >= stop:
            px = max(stop, o[j])
            total += rem * (e - px) / e * 100
            rem = 0.0
            break
        while done < len(tps) and ((h[j] >= tpp[done]) if lg else (l[j] <= tpp[done])):
            total += ws[done] * tps[done]
            rem -= ws[done]
            done += 1
            if mode == 2 and done == 1:
                trail_on = True
        if rem <= 1e-9:
            rem = 0.0
            break
        ext = max(ext, h[j]) if lg else min(ext, l[j])
    if rem > 1e-9:
        total += rem * side * (c[end] - e) / e * 100
    return total

COLS = ["pair", "tf", "spec", "rank", "side", "ts", "hour", "adx", "since", "flip10", "pre20",
        "ps", "p3", "pe", "pt", "pa", "sl_a", "pc", "f1", "f3", "f6", "f12", "f24"]

def events(df, tf, pair, rank, spec, fast, slow):
    df = df.copy()
    df["ema"] = df["close"].ewm(span=fast, adjust=False).mean()
    df["ma"] = df["close"].rolling(slow).mean()
    add_adx_atr(df)
    o, h, l, c = (df[k].values for k in ["open", "high", "low", "close"])
    ema, ma, adx, atrp, tm = (df[k].values for k in ["ema", "ma", "adx", "atrp", "time"])
    n = len(df)
    up = np.zeros(n, bool)
    dn = np.zeros(n, bool)
    up[1:] = (ema[:-1] <= ma[:-1]) & (ema[1:] > ma[1:])
    dn[1:] = (ema[:-1] >= ma[:-1]) & (ema[1:] < ma[1:])
    cross = np.flatnonzero(up | dn)
    mh = MAXHOLD[tf]
    lo = max(200, slow + 5)
    out = []
    for p, i in enumerate(cross):
        if i < lo or i > n - 3:
            continue
        side = 1 if up[i] else -1
        since = int(i - cross[p - 1]) if p > 0 else 999
        flip10 = bool(p + 1 < len(cross) and cross[p + 1] - i <= 10)
        ts = float(tm[i])
        ts = ts / 1000 if ts > 1e11 else ts
        k = i + 1
        ps = run_exit(o, h, l, c, k, side, SL, [TPS[-1]], [1.0], 0, TRAIL, mh)
        p3 = run_exit(o, h, l, c, k, side, SL, TPS, WS, 0, TRAIL, mh)
        pe = run_exit(o, h, l, c, k, side, SL, TPS, WS, 2, TRAIL, mh)   # trail starts after TP1 (comparison)
        pt = run_exit(o, h, l, c, k, side, SL, TPS, WS, 1, TRAIL, mh)   # YOUR SYSTEM: trail active from entry
        sl_a = float(min(max(2 * atrp[i], 0.5), 10.0))
        pa = run_exit(o, h, l, c, k, side, sl_a, [sl_a, 2 * sl_a, 3 * sl_a], WS, 1, TRAIL, mh)
        pc = run_exit(o, h, l, c, i + 2, side, SL, TPS, WS, 1, TRAIL, mh) if side * (c[i + 1] - c[i]) > 0 else np.nan
        fwd = [side * (c[i + q] - o[k]) / o[k] * 100 if i + q <= n - 1 else np.nan for q in HOR]
        pre20 = side * (c[i] - c[i - 20]) / c[i - 20] * 100
        out.append((pair, tf, spec, rank, side, ts, int((ts // 3600) % 24), float(adx[i]),
                    since, flip10, pre20, ps, p3, pe, pt, pa, sl_a, pc, *fwd))
    return out

def run_pair(job):
    pair, rank = job
    out = []
    try:
        frames = []
        d1 = fetch(pair, "60", 60, DAYS["1h"])
        if d1 is not None and len(d1) >= 500:
            frames += [("1h", d1), ("4h", to_4h(d1))]
        d15 = fetch(pair, "15", 15, DAYS["15m"])
        if d15 is not None and len(d15) >= 400:
            frames.append(("15m", d15))
        for tf, df in frames:
            if len(df) < 300:
                continue
            for spec, (f, s) in SPECS.items():
                if tf != "1h" and spec != "base":
                    continue
                out += events(df, tf, pair, rank, spec, f, s)
    except Exception as ex:
        print(pair, "error:", ex)
    return out

# ---- MAIN ----
if __name__ == "__main__":
    pairs = top_pairs()
    print("pairs:", len(pairs))
    records = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for out in ex.map(run_pair, [(p, i + 1) for i, p in enumerate(pairs)]):
            records += out
    print("records:", len(records))
    E = pd.DataFrame(records, columns=COLS)
    E.to_csv("raw_trades.csv", index=False)

    def series(d, fee, col):
        if col == "atr":
            return (d.pa - fee) / d.sl_a
        return ((d[col] - fee) / SL).dropna()

    def line(name, d, col, q1, q2):
        r10 = series(d, 0.10, col)
        n = len(r10)
        if n < 30:
            return f"{name:<16} n={n} (too few)"
        avg = r10.mean()
        m = 1.96 * r10.std() / np.sqrt(n)
        r20 = series(d, 0.20, col)
        a20 = r20.mean()
        ts = d.ts.loc[r20.index]
        th = [r20[ts < q1].mean(), r20[(ts >= q1) & (ts < q2)].mean(), r20[ts >= q2].mean()]
        mark = ""
        if a20 > 0 and min(th) > 0:
            mark = "**" if a20 > m else "*"
        return (f"{name:<16} n={n} w={(r10 > 0).mean() * 100:.0f}% {avg:+.3f}+-{m:.3f} "
                f"f20={a20:+.3f} t={th[0]:+.2f}/{th[1]:+.2f}/{th[2]:+.2f} {mark}")

    def mm(x):
        x = x.dropna()
        if len(x) < 30:
            return "n/a"
        return f"{x.mean():+.2f}+-{1.96 * x.std() / np.sqrt(len(x)):.2f}"

    lines = [f"BACKTEST 4 (top {TOP_N}, SL{SL} TP1/2/3={TPS[0]:g}/{TPS[1]:g}/{TPS[2]:g} 1/3 each, "
             f"trail {TRAIL}% from entry, ADX>={ADX_MIN}, next open)",
             "avgR@0.10 fee +- 95% margin | f20 = avgR at 0.20% fee | t = thirds of period at 0.20% fee",
             "* = f20>0 and all thirds>0 | ** = also f20 bigger than margin"]

    lines.append("\nPART 1 - GROSS EDGE (avg % move in signal direction, NO fees, NO stops)")
    for tf in ("1h", "4h", "15m"):
        d = E[(E.tf == tf) & (E.spec == "base") & (E.adx >= ADX_MIN)]
        if len(d) < 30:
            lines.append(f"{tf}: too few")
            continue
        lines.append(f"{tf} n={len(d)} | 20 candles BEFORE cross: {mm(d.pre20)}")
        lines.append("  after: " + " ".join(f"h{q}={mm(d['f' + str(q)])}" for q in HOR))
        lines.append(f"  long h12={mm(d[d.side == 1].f12)} h24={mm(d[d.side == 1].f24)} | "
                     f"short h12={mm(d[d.side == -1].f12)} h24={mm(d[d.side == -1].f24)}")
        lines.append(f"  crosses reversed within 10 candles: {d.flip10.mean() * 100:.0f}%")

    lines.append("\nPART 2 - FEE DRAG (1h, your system: SL, TP1/2/3, trail active from entry)")
    d = E[(E.tf == "1h") & (E.spec == "base") & (E.adx >= ADX_MIN)]
    if len(d) >= 30:
        lines.append("  " + " | ".join(f"fee {f:.2f}%: {series(d, f, 'pt').mean():+.3f}R" for f in FEES))
        lines.append(f"  one 0.10% fee costs {0.10 / SL:.3f}R per trade at a {SL}% stop")
        r = series(d, 0.10, "pt")
        lines.append(f"  share of trades closed in profit: {(r > 0).mean() * 100:.0f}% | "
                     f"avg win {r[r > 0].mean():+.2f}R | avg loss {r[r <= 0].mean():+.2f}R")
        lines.append(f"  closed with a loss under 0.2% (stopped by the trail): {((d.pt > -0.2) & (d.pt < 0)).mean() * 100:.0f}% | "
                     f"reached TP1: {(d.pt >= 1.0).mean() * 100:.0f}%")

    lines.append("\nPART 3 - EXIT STYLES (1h, same entries)")
    B = E[(E.tf == "1h") & (E.spec == "base")]
    BA = B[B.adx >= ADX_MIN]
    if len(BA) >= 30:
        q1, q2 = BA.ts.quantile([1 / 3, 2 / 3])
        for name, col in [("single TP 6%", "ps"), ("TP1/2/3 no trail", "p3"),
                          (f"trail {TRAIL}% after TP1", "pe"), ("YOUR SYSTEM (base)", "pt")]:
            lines.append(line(name, BA, col, q1, q2))

        lines.append("\nPART 4 - ONE CHANGE AT A TIME vs YOUR SYSTEM (1h, one year)")
        rows = [
            ("BASE", BA, "pt"),
            ("len ema20/ma50", E[(E.tf == "1h") & (E.spec == "e20s50") & (E.adx >= ADX_MIN)], "pt"),
            ("len ema50/ma100", E[(E.tf == "1h") & (E.spec == "e50s100") & (E.adx >= ADX_MIN)], "pt"),
            ("len ema100/ma200", E[(E.tf == "1h") & (E.spec == "e100s200") & (E.adx >= ADX_MIN)], "pt"),
            ("ADX none", B, "pt"),
            ("ADX>=25", B[B.adx >= 25], "pt"),
            ("ADX>=30", B[B.adx >= 30], "pt"),
            ("confirm 1 bar", BA, "pc"),
            ("ATR stop 2x", BA, "atr"),
            ("long only", BA[BA.side == 1], "pt"),
            ("short only", BA[BA.side == -1], "pt"),
            ("top10 coins", BA[BA["rank"] <= 10], "pt"),
            ("top25 coins", BA[BA["rank"] <= 25], "pt"),
            ("UTC 00-08", BA[BA.hour < 8], "pt"),
            ("UTC 08-16", BA[(BA.hour >= 8) & (BA.hour < 16)], "pt"),
            ("UTC 16-24", BA[BA.hour >= 16], "pt"),
            ("cooldown>=20", BA[BA.since >= 20], "pt"),
        ]
        for name, dd, col in rows:
            lines.append(line(name, dd, col, q1, q2))
    for tf in ("4h", "15m"):
        d = E[(E.tf == tf) & (E.spec == "base") & (E.adx >= ADX_MIN)]
        if len(d) >= 30:
            a, b = d.ts.quantile([1 / 3, 2 / 3])
            lines.append(line(f"BASE on {tf}", d, "pt", a, b))

    pd.DataFrame({"line": lines}).to_csv("results.csv", index=False)
    msg = "\n".join(lines)
    print(msg)
    send_long(msg)
