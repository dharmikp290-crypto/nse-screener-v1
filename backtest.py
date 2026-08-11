#!/usr/bin/env python3
"""
NSE Screener — Backtest Engine
===============================

આ એ જ rules ને છેલ્લા વર્ષોના data પર ચલાવીને કહે છે કે ખરેખર શું થયું હોત.

પ્રામાણિકતા માટે જે ધ્યાન રાખ્યું છે:
  • કોઈ lookahead નથી — દરેક નિર્ણય ફક્ત તે દિવસ સુધીના data પરથી
  • Signal આગલા દિવસે બંધ થયા પછી, entry બીજા દિવસે (વાસ્તવિક રીતે)
  • બ્રોકરેજ, STT, slippage બધું બાદ કરેલું
  • એક જ દિવસે SL અને target બંને અડે તો SL ગણ્યો (સાચવીને)
  • Gap-down થાય તો SL ના ભાવે નહીં, ખૂલેલા ભાવે નીકળ્યા ગણ્યા

વાપરવા:
    python backtest.py
    python backtest.py --years 3 --risk 1.0 --no-regime
"""

import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# ખર્ચ — મોટા ભાગના backtest અહીં જ જૂઠું બોલે છે
# --------------------------------------------------------------------------
BROKERAGE_PCT = 0.03      # discount broker, દરેક બાજુ
STT_SELL_PCT  = 0.10      # delivery વેચાણ પર
OTHER_PCT     = 0.02      # exchange + GST + stamp
SLIPPAGE_PCT  = 0.10      # ધારેલા ભાવ કરતાં ખરાબ ભાવ મળે તે

MAX_HOLD_DAYS = 15
MAX_POSITIONS = 5
MAX_POS_PCT   = 25.0      # એક stock માં મૂડીના કેટલા % થી વધુ નહીં


# ══════════════════════════════════════════════════════════════
#  INDICATORS  (app.py જેવા જ — બદલશો નહીં, નહીં તો backtest જૂઠું બોલશે)
# ══════════════════════════════════════════════════════════════

def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def wilder(s, n):
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def rsi(close, n=14):
    d = close.diff()
    g = wilder(d.clip(lower=0), n)
    l = wilder(-d.clip(upper=0), n)
    return (100 - 100 / (1 + g / l.replace(0, np.nan))).fillna(50)


def true_range(df):
    pc = df["Close"].shift(1)
    return pd.concat([df["High"] - df["Low"],
                      (df["High"] - pc).abs(),
                      (df["Low"] - pc).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return wilder(true_range(df), n)


def adx(df, n=14):
    up, dn = df["High"].diff(), -df["Low"].diff()
    p = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    m = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = wilder(true_range(df), n).replace(0, np.nan)
    pdi, mdi = 100 * wilder(p, n) / a, 100 * wilder(m, n) / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return wilder(dx.fillna(0), n)


# ══════════════════════════════════════════════════════════════
#  PRECOMPUTE — બધા indicator એક જ વાર (બધા causal છે,
#  એટલે ભવિષ્યની માહિતી લીક થતી નથી)
# ══════════════════════════════════════════════════════════════

def precompute(df):
    p = pd.DataFrame(index=df.index)
    c = df["Close"]
    p["open"], p["high"], p["low"], p["close"] = df["Open"], df["High"], df["Low"], c
    p["e20"], p["e50"], p["e200"] = ema(c, 20), ema(c, 50), ema(c, 200)
    p["rsi"] = rsi(c)
    p["atr"] = atr(df)
    p["adx"] = adx(df)
    v20 = df["Volume"].rolling(20).mean()
    p["avg_vol20"] = v20
    p["vol_ratio"] = df["Volume"] / v20.replace(0, np.nan)
    p["turnover_cr"] = (c * df["Volume"]).rolling(20).mean() / 1e7
    p["hi252"] = df["High"].rolling(252).max()
    p["ret63"] = c.pct_change(63) * 100
    p["swing_low6"] = df["Low"].rolling(6).min()
    return p


# ══════════════════════════════════════════════════════════════
#  SCORING — app.py ના swing_scan સાથે અક્ષરશઃ સરખું
# ══════════════════════════════════════════════════════════════

MIN_PRICE, MAX_PRICE = 30.0, 15000.0
MIN_AVG_VOLUME, MIN_TURNOVER_CR = 300_000, 10.0
SWING_ATR_STOP, SWING_RR = 1.5, 2.5


def score_at(p, i, bench_ret63):
    """i મા દિવસે આ stock નો score. None = filter માં પાસ ના થયું."""
    r = p.iloc[i]
    close, a = r["close"], r["atr"]
    if not np.isfinite([close, a, r["e200"], r["rsi"], r["hi252"], r["ret63"]]).all():
        return None
    if a <= 0:
        return None

    # liquidity
    if not (MIN_PRICE <= close <= MAX_PRICE):
        return None
    if r["avg_vol20"] < MIN_AVG_VOLUME or r["turnover_cr"] < MIN_TURNOVER_CR:
        return None

    # hard filters
    if close < r["e200"]:
        return None
    if not (40 <= r["rsi"] <= 75):
        return None
    atr_pct = a / close * 100
    if not (1.0 <= atr_pct <= 8.0):
        return None

    from_high = (r["hi252"] - close) / r["hi252"] * 100
    rs = r["ret63"] - bench_ret63
    vr = r["vol_ratio"] if np.isfinite(r["vol_ratio"]) else 0.0
    adx_v = r["adx"] if np.isfinite(r["adx"]) else 0.0

    s = 0
    s += 8 if close > r["e20"] else 0
    s += 9 if r["e20"] > r["e50"] else 0
    s += 8 if r["e50"] > r["e200"] else 0

    rv = r["rsi"]
    s += 15 if 52 <= rv <= 66 else 10 if 45 <= rv < 52 else 7 if 66 < rv <= 72 else 3
    s += 15 if vr >= 2.0 else 11 if vr >= 1.4 else 6 if vr >= 1.0 else 2
    s += 20 if rs >= 12 else 15 if rs >= 6 else 10 if rs >= 0 else 2
    s += 15 if from_high <= 5 else 12 if from_high <= 12 else 7 if from_high <= 22 else 2
    s += 10 if adx_v >= 28 else 6 if adx_v >= 20 else 1

    stretch = (close - r["e20"]) / a
    if stretch > 3.0:
        s -= 15
    elif stretch > 2.0:
        s -= 7

    sl = min(close - SWING_ATR_STOP * a, r["swing_low6"])
    if sl <= 0 or close - sl <= 0:
        return None

    return {"score": s, "close": close, "sl": sl,
            "target": close + SWING_RR * (close - sl),
            "entry_trigger": r["high"] + 0.05}


# ══════════════════════════════════════════════════════════════
#  REGIME — app.py જેવું જ, પણ દરેક દિવસ માટે અગાઉથી ગણેલું
# ══════════════════════════════════════════════════════════════

def regime_series(bench):
    c = bench["Close"]
    e20, e50, e200 = ema(c, 20), ema(c, 50), ema(c, 200)
    hi = c.rolling(252).max()
    fh = (hi - c) / hi * 100

    pts = (30 * (c > e200) + 20 * (e50 > e200) + 15 * (c > e50) + 10 * (c > e20))
    pts = pts + np.select([fh < 5, fh < 10, fh < 15, fh < 25], [25, 18, 12, 6], 0)

    mult = pd.Series(np.select([pts >= 80, pts >= 60, pts >= 40],
                               [1.0, 0.75, 0.5], 0.25), index=c.index)
    name = pd.Series(np.select([pts >= 80, pts >= 60, pts >= 40],
                               ["મજબૂત", "ઠીક", "સાવધ"], "નબળું"), index=c.index)
    return mult, name


# ══════════════════════════════════════════════════════════════
#  COSTS
# ══════════════════════════════════════════════════════════════

def buy_cost(value):
    return value * (BROKERAGE_PCT + OTHER_PCT) / 100


def sell_cost(value):
    return value * (BROKERAGE_PCT + STT_SELL_PCT + OTHER_PCT) / 100


# ══════════════════════════════════════════════════════════════
#  SIMULATION
# ══════════════════════════════════════════════════════════════

def backtest(pre, bench, capital=100_000, risk_pct=1.0, top_n=5,
             use_regime=True, min_score=0, warmup=260):
    """
    દરરોજ: પહેલા ખુલ્લી position સંભાળો, પછી ગઈકાલના signal પર entry લો.
    Signal હંમેશા t-1 ના data પરથી → lookahead નથી.
    """
    dates = bench.index
    reg_mult, reg_name = regime_series(bench)
    bench_ret63 = (bench["Close"].pct_change(63) * 100).reindex(dates)

    equity = capital
    cash = capital
    open_pos = {}
    trades, curve = [], []

    for i in range(warmup, len(dates)):
        today = dates[i]

        # ---------- 1. ખુલ્લી position તપાસો ----------
        for sym in list(open_pos):
            pos = open_pos[sym]
            p = pre[sym]
            if today not in p.index:
                continue
            row = p.loc[today]
            o, h, l = row["open"], row["high"], row["low"]
            exit_px, reason = None, None

            if o <= pos["sl"]:                      # gap-down: SL ના ભાવે નહીં મળે
                exit_px, reason = o, "Gap-down SL"
            elif l <= pos["sl"]:                    # બંને અડે તો SL પહેલો (સાચવીને)
                exit_px, reason = pos["sl"], "SL"
            elif h >= pos["target"]:
                exit_px, reason = pos["target"], "Target"
            elif (i - pos["entry_i"]) >= MAX_HOLD_DAYS:
                exit_px, reason = row["close"], "સમય પૂરો"

            if exit_px is not None:
                exit_px *= (1 - SLIPPAGE_PCT / 100)
                gross = exit_px * pos["qty"]
                net = gross - sell_cost(gross)
                cash += net
                pnl = net - pos["cost_basis"]
                trades.append({
                    "Symbol": sym, "Entry": pos["entry_date"], "Exit": today,
                    "Days": (today - pos["entry_date"]).days,
                    "Buy": round(pos["entry_px"], 2), "Sell": round(exit_px, 2),
                    "Qty": pos["qty"], "PnL": round(pnl, 0),
                    "Return%": round(pnl / pos["cost_basis"] * 100, 2),
                    "Reason": reason, "Score": pos["score"],
                })
                del open_pos[sym]

        # ---------- 2. નવા signal (ગઈકાલના data પરથી) ----------
        if len(open_pos) < MAX_POSITIONS:
            br = bench_ret63.iloc[i - 1]
            cands = []
            if np.isfinite(br):
                for sym, p in pre.items():
                    if sym in open_pos or dates[i - 1] not in p.index:
                        continue
                    j = p.index.get_loc(dates[i - 1])
                    sig = score_at(p, j, br)
                    if sig and sig["score"] >= min_score:
                        cands.append((sym, sig))
            cands.sort(key=lambda x: -x[1]["score"])

            mult = reg_mult.iloc[i - 1] if use_regime else 1.0
            for sym, sig in cands[:top_n]:
                if len(open_pos) >= MAX_POSITIONS:
                    break
                p = pre[sym]
                if today not in p.index:
                    continue
                row = p.loc[today]
                trig = sig["entry_trigger"]
                if row["high"] < trig:              # ભાવ ટ્રિગર સુધી પહોંચ્યો જ નહીં
                    continue

                fill = max(trig, row["open"]) * (1 + SLIPPAGE_PCT / 100)
                if fill <= sig["sl"]:
                    continue

                per_share_risk = fill - sig["sl"]
                rupee_risk = equity * risk_pct / 100 * mult
                qty = int(rupee_risk / per_share_risk)
                qty = min(qty, int(equity * MAX_POS_PCT / 100 / fill))
                if qty < 1:
                    continue

                gross = fill * qty
                total = gross + buy_cost(gross)
                if total > cash:
                    qty = int((cash * 0.99) / (fill * 1.001))
                    if qty < 1:
                        continue
                    gross = fill * qty
                    total = gross + buy_cost(gross)

                cash -= total
                open_pos[sym] = {
                    "qty": qty, "entry_px": fill, "entry_date": today, "entry_i": i,
                    "sl": sig["sl"], "target": sig["target"],
                    "cost_basis": total, "score": sig["score"],
                }

        # ---------- 3. દિવસના અંતે equity ----------
        holdings = 0.0
        for sym, pos in open_pos.items():
            p = pre[sym]
            px = p.loc[today, "close"] if today in p.index else pos["entry_px"]
            holdings += px * pos["qty"]
        equity = cash + holdings
        curve.append({"date": today, "equity": equity,
                      "open_positions": len(open_pos),
                      "regime": reg_name.iloc[i]})

    return pd.DataFrame(trades), pd.DataFrame(curve).set_index("date")


# ══════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════

def metrics(trades, curve, bench, capital):
    if curve.empty:
        return {}
    eq = curve["equity"]
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.01)
    total_ret = (eq.iloc[-1] / capital - 1) * 100
    cagr = ((eq.iloc[-1] / capital) ** (1 / years) - 1) * 100
    dd = (eq / eq.cummax() - 1) * 100

    b = bench["Close"].reindex(eq.index).ffill()
    bh_ret = (b.iloc[-1] / b.iloc[0] - 1) * 100
    bh_dd = ((b / b.cummax() - 1) * 100).min()

    m = {
        "વર્ષ": round(years, 1),
        "કુલ trades": len(trades),
        "કુલ વળતર %": round(total_ret, 1),
        "CAGR %": round(cagr, 1),
        "Max drawdown %": round(dd.min(), 1),
        "Nifty વળતર %": round(bh_ret, 1),
        "Nifty drawdown %": round(bh_dd, 1),
    }

    if len(trades):
        w = trades[trades.PnL > 0]
        l = trades[trades.PnL <= 0]
        gp, gl = w.PnL.sum(), abs(l.PnL.sum())
        m.update({
            "જીત %": round(len(w) / len(trades) * 100, 1),
            "સરેરાશ નફો ₹": round(w.PnL.mean(), 0) if len(w) else 0,
            "સરેરાશ નુકસાન ₹": round(l.PnL.mean(), 0) if len(l) else 0,
            "Profit factor": round(gp / gl, 2) if gl > 0 else float("inf"),
            "દર trade સરેરાશ ₹": round(trades.PnL.mean(), 0),
            "સરેરાશ દિવસ": round(trades.Days.mean(), 1),
        })
    # જોખમ-સહિતનું વળતર
    daily = eq.pct_change().dropna()
    if len(daily) > 30 and daily.std() > 0:
        m["Sharpe (અંદાજે)"] = round(daily.mean() / daily.std() * np.sqrt(252), 2)
    return m


def exit_breakdown(trades):
    if trades.empty:
        return pd.DataFrame()
    g = trades.groupby("Reason").agg(
        trades=("PnL", "size"), કુલ_PnL=("PnL", "sum"), સરેરાશ=("PnL", "mean"))
    g["હિસ્સો %"] = (g["trades"] / g["trades"].sum() * 100).round(1)
    return g.round(0).sort_values("trades", ascending=False)


DEFAULT_UNIVERSE = """
RELIANCE HDFCBANK ICICIBANK INFY TCS ITC LT SBIN BHARTIARTL AXISBANK
KOTAKBANK HINDUNILVR BAJFINANCE ASIANPAINT MARUTI TITAN SUNPHARMA ULTRACEMCO
NESTLEIND WIPRO NTPC POWERGRID TATAMOTORS TATASTEEL JSWSTEEL HCLTECH
ADANIENT ADANIPORTS ONGC COALINDIA GRASIM TECHM INDUSINDBK BAJAJFINSV
DRREDDY CIPLA DIVISLAB BRITANNIA EICHERMOT HEROMOTOCO BAJAJ-AUTO SHRIRAMFIN
APOLLOHOSP HINDALCO BPCL IOC TATACONSUM SBILIFE HDFCLIFE M&M
DLF GODREJCP PIDILITIND HAVELLS DABUR MARICO SIEMENS ABB
BEL HAL BHEL IRCTC IRFC RVNL PFC RECLTD
CANBK PNB BANKBARODA FEDERALBNK IDFCFIRSTB AUBANK BANDHANBNK
LICI ICICIGI ICICIPRULI MUTHOOTFIN CHOLAFIN LTF PEL
LUPIN AUROPHARMA TORNTPHARM ALKEM ZYDUSLIFE GLENMARK BIOCON LAURUSLABS
PERSISTENT COFORGE MPHASIS LTIM OFSS TATAELXSI
VEDL NATIONALUM SAIL JINDALSTEL NMDC APLAPOLLO
AMBUJACEM SHREECEM ACC DALBHARAT JKCEMENT RAMCOCEM
TVSMOTOR BOSCHLTD MOTHERSON BALKRISIND MRF ASHOKLEY ESCORTS
TRENT PAGEIND ABFRL VBL UNITDSPR COLPAL GODREJPROP OBEROIRLTY
INDIGO GAIL PETRONET IGL ATGL TATAPOWER ADANIGREEN TORNTPOWER
ZOMATO PAYTM NYKAA POLICYBZR DMART JUBLFOOD
CUMMINSIND POLYCAB DIXON KEI THERMAX SUPREMEIND ASTRAL
MAXHEALTH FORTIS SYNGENE METROPOLIS
IDEA YESBANK SUZLON JIOFIN NHPC SJVN
""".split()


# ══════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════

def load_data(symbols, years):
    import yfinance as yf
    tk = [f"{s}.NS" for s in symbols] + ["^NSEI"]
    print(f"  → {len(tk)} symbols ના {years} વર્ષનો data લાવી રહ્યો છું...")
    raw = yf.download(tk, period=f"{years+2}y", interval="1d",
                      group_by="ticker", auto_adjust=False, progress=False, threads=True)
    out = {}
    for t in tk:
        try:
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            df = df.dropna(subset=["Close"])
            if len(df) >= 300:
                out[t] = df
        except (KeyError, TypeError):
            continue
    bench = out.pop("^NSEI", None)
    print(f"  → {len(out)} stocks + Nifty મળ્યા")
    return out, bench


def show(title, m, trades, curve):
    print(f"\n{'='*62}\n  {title}\n{'='*62}")
    if not m:
        print("  કોઈ trade થયો જ નથી.")
        return
    for k, v in m.items():
        print(f"  {k:22} {v}")
    if len(trades):
        print(f"\n  Exit ના કારણો:")
        print("  " + exit_breakdown(trades).to_string().replace("\n", "\n  "))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=3)
    ap.add_argument("--capital", type=float, default=100000)
    ap.add_argument("--risk", type=float, default=1.0)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--min-score", type=int, default=0)
    ap.add_argument("--no-regime", action="store_true")
    ap.add_argument("--compare", action="store_true", help="regime ચાલુ vs બંધ સરખાવો")
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()

    try:
        import yfinance  # noqa
    except ImportError:
        raise SystemExit("pip install yfinance pandas numpy")

    data, bench = load_data(DEFAULT_UNIVERSE, args.years)
    if bench is None:
        raise SystemExit("Nifty નો data નથી મળ્યો.")

    print("  → Indicators ગણી રહ્યો છું...")
    pre = {s: precompute(d) for s, d in data.items()}

    runs = [("Regime filter ચાલુ", True), ("Regime filter બંધ", False)] if args.compare \
        else [("Backtest પરિણામ", not args.no_regime)]

    for title, use_reg in runs:
        print(f"\n  → ચલાવી રહ્યો છું: {title}")
        t, c = backtest(pre, bench, args.capital, args.risk, args.top,
                        use_regime=use_reg, min_score=args.min_score)
        show(title, metrics(t, c, bench, args.capital), t, c)
        if args.csv and len(t):
            fn = f"trades_{'regime' if use_reg else 'noregime'}.csv"
            t.to_csv(fn, index=False)
            print(f"\n  ✔ {fn} saved")

    print(f"\n{'='*62}")
    print("  ⚠️  ભૂતકાળનું પરિણામ ભવિષ્યની ગેરંટી નથી.")
    print("      આ universe આજના liquid stocks નું છે — જે કંપનીઓ")
    print("      વચ્ચે તૂટી ગઈ તે એમાં નથી (survivorship bias).")
    print(f"{'='*62}\n")


if __name__ == "__main__":
    main()
