"""
NSE Screener — Streamlit App
ચલાવવા:  streamlit run app.py
"""
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(page_title="NSE Screener", page_icon="📊", layout="wide")

# CONFIG


BENCHMARK = "^NSEI"          # Nifty 50

# Liquidity gates — આનાથી નીચેના stocks skip થશે
MIN_PRICE          = 30.0        # ₹
MAX_PRICE          = 15000.0     # ₹
MIN_AVG_VOLUME     = 300_000     # shares, 20-day avg
MIN_TURNOVER_CR    = 10.0        # ₹ crore, 20-day avg daily turnover

# Risk / reward
SWING_ATR_STOP     = 1.5         # SL = entry - 1.5*ATR
SWING_RR           = 2.5         # Target = entry + 2.5 * risk
INTRA_ATR_STOP     = 1.0
INTRA_RR           = 2.0

# Default universe: liquid NSE large + midcaps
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



# INDICATORS  (pure pandas — કોઈ TA-Lib ની જરૂર નથી)


def ema(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(span=n, adjust=False).mean()


def wilder(series: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing — RSI/ATR/ADX માટે વપરાય છે."""
    return series.ewm(alpha=1.0 / n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = wilder(gain, n)
    avg_loss = wilder(loss, n)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["Close"].shift(1)
    return pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return wilder(true_range(df), n)


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["High"].diff()
    down = -df["Low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    _atr = wilder(true_range(df), n).replace(0, np.nan)
    plus_di = 100 * wilder(plus_dm, n) / _atr
    minus_di = 100 * wilder(minus_dm, n) / _atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return wilder(dx.fillna(0), n)


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """Intraday VWAP — દરરોજ reset થાય."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    pv = tp * df["Volume"]
    day = df.index.normalize()
    return pv.groupby(day).cumsum() / df["Volume"].groupby(day).cumsum().replace(0, np.nan)



# DATA


def load_universe(path=None):
    if path:
        with open(path) as f:
            syms = [ln.strip().upper() for ln in f if ln.strip() and not ln.startswith("#")]
    else:
        syms = DEFAULT_UNIVERSE
    return [s if s.endswith(".NS") else f"{s}.NS" for s in syms]


def download(tickers, period, interval):
    import yfinance as yf
    print(f"  → Downloading {len(tickers)} symbols ({interval}, {period}) ...")
    raw = yf.download(
        tickers, period=period, interval=interval,
        group_by="ticker", auto_adjust=False,
        progress=False, threads=True,
    )
    out = {}
    for t in tickers:
        try:
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            df = df.dropna(subset=["Close"])
            if len(df) >= 30:
                out[t] = df
        except (KeyError, TypeError):
            continue
    print(f"  → {len(out)} symbols ના valid data મળ્યા")
    return out



# LIQUIDITY GATE


def passes_liquidity(df):
    price = df["Close"].iloc[-1]
    avg_vol = df["Volume"].tail(20).mean()
    turnover_cr = (df["Close"].tail(20) * df["Volume"].tail(20)).mean() / 1e7
    if not (MIN_PRICE <= price <= MAX_PRICE):
        return False, "price band"
    if avg_vol < MIN_AVG_VOLUME:
        return False, "low volume"
    if turnover_cr < MIN_TURNOVER_CR:
        return False, "low turnover"
    return True, ""



# SWING SCAN  (daily timeframe, hold 3-15 days)


def swing_scan(daily_data, bench_ret_63):
    rows = []
    for tkr, df in daily_data.items():
        if len(df) < 210:
            continue
        ok, _ = passes_liquidity(df)
        if not ok:
            continue

        c = df["Close"]
        close = c.iloc[-1]
        e20, e50, e200 = ema(c, 20).iloc[-1], ema(c, 50).iloc[-1], ema(c, 200).iloc[-1]
        r = rsi(c).iloc[-1]
        a = atr(df).iloc[-1]
        adx_val = adx(df).iloc[-1]
        vol_ratio = df["Volume"].iloc[-1] / max(df["Volume"].tail(20).mean(), 1)
        hi_52w = df["High"].tail(252).max()
        from_high = (hi_52w - close) / hi_52w * 100
        ret_63 = (close / c.iloc[-64] - 1) * 100
        rs = ret_63 - bench_ret_63          # relative strength vs Nifty
        atr_pct = a / close * 100

        # --- hard filters ---
        if close < e200:                    # long-term downtrend → skip
            continue
        if not (40 <= r <= 75):
            continue
        if not (1.0 <= atr_pct <= 8.0):     # ખૂબ સુસ્ત કે ખૂબ ઉછળતો — બંને ટાળો
            continue

        # --- scoring (100) ---
        score, why = 0, []

        if close > e20:            score += 8;  why.append("20EMA ઉપર")
        if e20 > e50:              score += 9;  why.append("20>50EMA")
        if e50 > e200:             score += 8;  why.append("50>200EMA")

        if 52 <= r <= 66:          score += 15; why.append(f"RSI {r:.0f} sweet-spot")
        elif 45 <= r < 52:         score += 10; why.append(f"RSI {r:.0f} pullback")
        elif 66 < r <= 72:         score += 7
        else:                      score += 3

        if vol_ratio >= 2.0:       score += 15; why.append(f"Vol {vol_ratio:.1f}x 🔥")
        elif vol_ratio >= 1.4:     score += 11; why.append(f"Vol {vol_ratio:.1f}x")
        elif vol_ratio >= 1.0:     score += 6
        else:                      score += 2

        if rs >= 12:               score += 20; why.append(f"RS +{rs:.0f}% ⭐")
        elif rs >= 6:              score += 15; why.append(f"RS +{rs:.0f}%")
        elif rs >= 0:              score += 10
        else:                      score += 2

        if from_high <= 5:         score += 15; why.append("52w high પાસે")
        elif from_high <= 12:      score += 12
        elif from_high <= 22:      score += 7
        else:                      score += 2

        if adx_val >= 28:          score += 10; why.append(f"ADX {adx_val:.0f} strong")
        elif adx_val >= 20:        score += 6
        else:                      score += 1

        # over-extended penalty — ભાગેલા stock પાછળ ના દોડો
        stretch = (close - e20) / a if a > 0 else 0
        if stretch > 3.0:
            score -= 15; why.append("⚠️ over-extended")
        elif stretch > 2.0:
            score -= 7

        # --- levels ---
        swing_low = df["Low"].tail(6).min()
        sl = min(close - SWING_ATR_STOP * a, swing_low)
        risk = close - sl
        if risk <= 0:
            continue
        target = close + SWING_RR * risk

        rows.append({
            "Symbol": tkr.replace(".NS", ""),
            "Score": round(score),
            "CMP": round(close, 1),
            "Entry>": round(df["High"].iloc[-1] + 0.05, 1),   # આજની high તૂટે ત્યારે
            "SL": round(sl, 1),
            "Target": round(target, 1),
            "Risk%": round(risk / close * 100, 1),
            "RSI": round(r),
            "RS%": round(rs, 1),
            "Vol_x": round(vol_ratio, 1),
            "FromHigh%": round(from_high, 1),
            "Why": ", ".join(why[:4]),
        })

    return pd.DataFrame(rows).sort_values("Score", ascending=False) if rows else pd.DataFrame()



# INTRADAY SCAN  (15-min timeframe)


def intraday_scan(intra_data, daily_data):
    rows = []
    for tkr, df in intra_data.items():
        d = daily_data.get(tkr)
        if d is None or len(d) < 60 or len(df) < 20:
            continue
        ok, _ = passes_liquidity(d)
        if not ok:
            continue

        # છેલ્લા session ના જ candles લો
        sessions = df.index.normalize().unique()
        cur = df[df.index.normalize() == sessions[-1]]
        if len(cur) < 3:
            continue

        px = cur["Close"].iloc[-1]
        vw = session_vwap(df).loc[cur.index]
        vwap_now = vw.iloc[-1]
        if pd.isna(vwap_now) or vwap_now <= 0:
            continue

        orb_hi = cur["High"].iloc[0]        # પહેલી 15-min candle
        orb_lo = cur["Low"].iloc[0]
        prev_close = d["Close"].iloc[-2] if len(d) >= 2 else cur["Open"].iloc[0]
        gap_pct = (cur["Open"].iloc[0] - prev_close) / prev_close * 100

        # સરખા સમય સુધીના volume ની સરખામણી
        vol_today = cur["Volume"].sum()
        n_bars = len(cur)
        prior = [df[df.index.normalize() == s]["Volume"].head(n_bars).sum()
                 for s in sessions[:-1]]
        prior = [v for v in prior if v > 0]
        vol_ratio = vol_today / np.mean(prior) if prior else 1.0

        a15 = atr(cur, min(14, max(2, len(cur) - 1))).iloc[-1]
        if pd.isna(a15) or a15 <= 0:
            continue

        above_vwap = (cur["Close"] > vw).mean()      # session નો કેટલો ભાग VWAP ઉપર
        d_close, d_e20, d_e50 = d["Close"].iloc[-1], ema(d["Close"], 20).iloc[-1], ema(d["Close"], 50).iloc[-1]

        # --- direction નક્કી કરો ---
        if px > vwap_now and px > orb_hi:
            side = "LONG"
        elif px < vwap_now and px < orb_lo:
            side = "SHORT"
        else:
            continue                                  # કોઈ clear setup નથી

        score, why = 0, []
        L = side == "LONG"

        # VWAP conviction
        frac = above_vwap if L else 1 - above_vwap
        if frac >= 0.8:   score += 25; why.append("VWAP પર મજબૂત પકડ")
        elif frac >= 0.6: score += 17; why.append("VWAP ની સાચી બાજુ")
        else:             score += 8

        # ORB strength
        rng = max(orb_hi - orb_lo, 1e-9)
        brk = (px - orb_hi) / rng if L else (orb_lo - px) / rng
        if brk >= 0.5:    score += 20; why.append("ORB strong breakout")
        elif brk >= 0.15: score += 15; why.append("ORB breakout")
        else:             score += 9

        # Volume
        if vol_ratio >= 2.0:   score += 20; why.append(f"Vol {vol_ratio:.1f}x 🔥")
        elif vol_ratio >= 1.3: score += 14; why.append(f"Vol {vol_ratio:.1f}x")
        elif vol_ratio >= 0.9: score += 7
        else:                  score += 2

        # Gap quality — નાનો gap સારો, મોટો gap જોખમી
        g = gap_pct if L else -gap_pct
        if 0.3 <= g <= 2.5:  score += 10; why.append(f"Gap {gap_pct:+.1f}%")
        elif -0.5 <= g < 0.3: score += 7
        elif g > 4:          score += 1; why.append("⚠️ મોટો gap")
        else:                score += 3

        # Daily trend alignment
        if L and d_close > d_e20 > d_e50:      score += 15; why.append("Daily uptrend")
        elif not L and d_close < d_e20 < d_e50: score += 15; why.append("Daily downtrend")
        elif L and d_close > d_e50:            score += 8
        elif not L and d_close < d_e50:        score += 8

        # Movement room
        atr_pct = a15 / px * 100
        if 0.35 <= atr_pct <= 1.5: score += 10
        elif atr_pct < 0.35:       score += 3; why.append("સુસ્ત")
        else:                      score += 5

        # --- levels ---
        if L:
            sl = min(px - INTRA_ATR_STOP * a15, vwap_now * 0.999)
            risk = px - sl
            tgt = px + INTRA_RR * risk
        else:
            sl = max(px + INTRA_ATR_STOP * a15, vwap_now * 1.001)
            risk = sl - px
            tgt = px - INTRA_RR * risk
        if risk <= 0:
            continue

        rows.append({
            "Symbol": tkr.replace(".NS", ""),
            "Side": side,
            "Score": round(score),
            "CMP": round(px, 1),
            "VWAP": round(vwap_now, 1),
            "SL": round(sl, 1),
            "Target": round(tgt, 1),
            "Risk%": round(risk / px * 100, 2),
            "ORB_H": round(orb_hi, 1),
            "ORB_L": round(orb_lo, 1),
            "Gap%": round(gap_pct, 2),
            "Vol_x": round(vol_ratio, 1),
            "Why": ", ".join(why[:4]),
        })

    return pd.DataFrame(rows).sort_values("Score", ascending=False) if rows else pd.DataFrame()



# POSITION SIZING HELPER


def add_qty(df, capital, risk_pct):
    """કેટલા shares લેવા — તમારા risk-per-trade પ્રમાણે."""
    if df.empty:
        return df
    rupee_risk = capital * risk_pct / 100
    per_share = df["CMP"] * df["Risk%"] / 100
    df = df.copy()
    df.insert(3, "Qty", (rupee_risk / per_share).replace([np.inf, -np.inf], 0).fillna(0).astype(int))
    return df

# ══════════════════════════════════════════════════════════════
#  CACHED DATA LAYER
# ══════════════════════════════════════════════════════════════

@st.cache_data(ttl=1800, show_spinner=False)
def get_daily(tickers):
    return download(tickers, period="2y", interval="1d")


@st.cache_data(ttl=300, show_spinner=False)
def get_intraday(tickers):
    return download(tickers, period="10d", interval="15m")


NIFTY50 = DEFAULT_UNIVERSE[:50]


# ══════════════════════════════════════════════════════════════
#  UI
# ══════════════════════════════════════════════════════════════

st.title("📊 NSE Screener")
st.caption("Swing અને Intraday માટે stock શોધે છે. ઓર્ડર મૂકતું નથી — નિર્ણય તમારો.")

with st.sidebar:
    st.header("⚙️ Settings")

    capital = st.number_input("તમારી capital (₹)", min_value=5000,
                              value=100000, step=5000)
    risk_pct = st.slider("એક trade માં જોખમ (%)", 0.25, 3.0, 1.0, 0.25,
                         help="1% એટલે ₹1,00,000 પર વધુમાં વધુ ₹1,000 નું નુકસાન")
    st.caption(f"👉 એક trade માં વધુમાં વધુ **₹{capital*risk_pct/100:,.0f}** નું જોખમ")

    st.divider()
    universe_choice = st.radio("કેટલા stocks scan કરવા?",
                               ["Nifty 50 (ઝડપી ~30 સેક)", "બધા 150 (ધીમું ~90 સેક)"])
    top_n = st.slider("કેટલા બતાવવા", 5, 25, 12)

    st.divider()
    st.caption("Data: Yahoo Finance (free, થોડો delay હોય છે)")

universe = NIFTY50 if universe_choice.startswith("Nifty 50") else DEFAULT_UNIVERSE
tickers = [f"{s}.NS" for s in universe]

run = st.button("🔍  Scan કરો", type="primary", width='stretch')

if run:
    with st.spinner("Data લાવી રહ્યો છું... પહેલી વાર થોડું ધીમું છે"):
        daily = dict(get_daily(tickers + [BENCHMARK]))
        bench = daily.pop(BENCHMARK, None)
        bench_ret = ((bench["Close"].iloc[-1] / bench["Close"].iloc[-64] - 1) * 100) \
                    if bench is not None and len(bench) > 64 else 0.0
        swing_df = swing_scan(daily, bench_ret)

    with st.spinner("Intraday candles ચકાસી રહ્યો છું..."):
        intra_df = intraday_scan(get_intraday(tickers), daily)

    st.session_state.update(
        swing=swing_df, intra=intra_df, bench=bench_ret,
        n_scanned=len(daily),
        when=datetime.now().strftime("%d-%b %H:%M"),
    )

if "swing" in st.session_state:
    c1, c2, c3 = st.columns(3)
    c1.metric("Nifty (3 મહિના)", f"{st.session_state.bench:+.1f}%")
    c2.metric("Scan કરેલા stocks", st.session_state.n_scanned)
    c3.metric("છેલ્લું scan", st.session_state.when)

    SCORE_COL = st.column_config.ProgressColumn(
        "Score", help="100 માંથી. 70+ = મજબૂત setup", format="%d", min_value=0, max_value=100)

    tab1, tab2, tab3 = st.tabs(["📈 Swing", "⚡ Intraday", "❓ કેમ વાંચવું"])

    with tab1:
        df = st.session_state.swing
        if df.empty:
            st.warning("આજે એકેય swing setup નથી મળ્યું. બજાર નબળું છે — રાહ જોવી એ પણ એક નિર્ણય છે.")
        else:
            shown = add_qty(df.head(top_n), capital, risk_pct)
            st.dataframe(shown, hide_index=True, width='stretch',
                         column_config={"Score": SCORE_COL})
            st.download_button("⬇️ CSV download", shown.to_csv(index=False),
                               f"swing_{datetime.now():%d%b}.csv", "text/csv")

    with tab2:
        df = st.session_state.intra
        if df.empty:
            st.warning("કોઈ clean VWAP/ORB setup નથી. આજે trade ના કરવો એ સૌથી સારો trade છે.")
        else:
            shown = add_qty(df.head(top_n), capital, risk_pct)
            st.dataframe(shown, hide_index=True, width='stretch',
                         column_config={"Score": SCORE_COL})
            st.download_button("⬇️ CSV download", shown.to_csv(index=False),
                               f"intraday_{datetime.now():%d%b}.csv", "text/csv")
            st.info("⏰ Intraday સવારે 9:45–10:15 વચ્ચે ચલાવો. Free data માં ~15 મિનિટનો delay હોય છે.")

    with tab3:
        st.markdown("""
| Column | અર્થ |
|---|---|
| **Score** | 100 માંથી. 70+ મજબૂત, 55–70 ઠીક, નીચે હોય તો છોડો |
| **Qty** | તમારા જોખમ પ્રમાણે કેટલા shares |
| **Entry>** | આ ભાવ તૂટે પછી જ ખરીદો |
| **SL** | અહીં નીકળી જવાનું. દલીલ નહીં કરવાની |
| **Target** | જોખમ કરતાં 2.5 ગણું વળતર |
| **RS%** | Nifty કરતાં કેટલું સારું ચાલ્યું |
| **Vol_x** | આજનો volume, સરેરાશ કરતાં કેટલા ગણો |
| **VWAP** | દિવસનો સરેરાશ ભાવ (intraday) |
| **ORB_H/L** | પહેલી 15-min candle ની high/low |

**Score ઊંચો = નફાની ગેરંટી નહીં.** એનો અર્થ ફક્ત એટલો કે આ stock માં અત્યારે એવી pattern દેખાય છે
જે ભૂતકાળમાં ઘણી વાર કામ કરી છે. ભવિષ્ય કોઈ tool નથી જાણતું.
        """)
else:
    st.info("👈 ડાબી બાજુ settings ગોઠવો, પછી **Scan કરો** દબાવો.")

st.divider()
st.caption("⚠️ આ investment advice નથી, ફક્ત એક technical filter છે. "
           "પૈસા લગાવતા પહેલા જાતે ચકાસો.")
