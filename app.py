import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timezone

st.set_page_config(page_title="EUR/USD Paper Scalper", page_icon="📊", layout="wide")
st.title("EUR/USD Paper Scalper")
st.caption("Research and simulation only • No broker connection • No live orders • No real-money execution")

st.warning("Paper trading only. Uploaded or fetched prices may be delayed or incomplete. Backtests do not predict future results. This app never connects to Exness or MetaTrader.")

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def prepare(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    aliases = {"datetime":"time", "timestamp":"time", "date":"time"}
    df = df.rename(columns=aliases)
    required = ["time","open","high","low","close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("CSV must contain columns: time, open, high, low, close. Missing: " + ", ".join(missing))
    df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
    for c in ["open","high","low","close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=required).sort_values("time").drop_duplicates("time")
    df = df[(df["high"] >= df["low"]) & (df["high"] >= df["open"]) & (df["high"] >= df["close"]) &
            (df["low"] <= df["open"]) & (df["low"] <= df["close"])]
    if len(df) < 60:
        raise ValueError("At least 60 valid candles are required.")
    return df.reset_index(drop=True)

def backtest(data, fast, slow, rsi_period, risk_pct, rr, spread_pips, max_trades_day, daily_stop_pct, starting):
    d = data.copy()
    d["ema_fast"] = d.close.ewm(span=fast, adjust=False).mean()
    d["ema_slow"] = d.close.ewm(span=slow, adjust=False).mean()
    d["rsi"] = rsi(d.close, rsi_period)
    # Entry signal is formed on a completed candle; execute at next candle open.
    cross_up = (d.ema_fast.shift(1) <= d.ema_slow.shift(1)) & (d.ema_fast > d.ema_slow)
    cross_dn = (d.ema_fast.shift(1) >= d.ema_slow.shift(1)) & (d.ema_fast < d.ema_slow)
    d["signal"] = np.where(cross_up & (d.rsi >= 50), 1, np.where(cross_dn & (d.rsi <= 50), -1, 0))
    equity = float(starting)
    peak = equity
    max_dd = 0.0
    trades, day_count = [], {}
    active = None
    daily_start = {}
    pip = 0.0001
    spread = spread_pips * pip
    for i in range(1, len(d)):
        row = d.iloc[i]
        day = row.time.date()
        if day not in daily_start:
            daily_start[day] = equity
            day_count[day] = 0
        # Resolve existing trade using candle OHLC; conservative assumption if SL and TP both touched.
        if active:
            exit_price, reason = None, None
            if active["side"] == 1:
                hit_sl = row.low <= active["sl"]
                hit_tp = row.high >= active["tp"]
            else:
                hit_sl = row.high >= active["sl"]
                hit_tp = row.low <= active["tp"]
            if hit_sl:
                exit_price, reason = active["sl"], "Stop loss"
            elif hit_tp:
                exit_price, reason = active["tp"], "Take profit"
            if exit_price is not None:
                # Long enters ask and exits bid; short enters bid and exits ask.
                gross = (exit_price - active["entry"]) * active["side"] / pip * active["pip_value"]
                pnl = gross - active["spread_cost"]
                equity += pnl
                trades.append({**active, "exit_time": row.time, "exit": exit_price, "reason": reason, "pnl": pnl, "equity": equity})
                active = None
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak-equity)/peak*100 if peak else 0)
        if active is None and d.iloc[i-1]["signal"] != 0:
            sig = int(d.iloc[i-1]["signal"])
            if day_count[day] >= max_trades_day:
                continue
            if equity <= daily_start[day] * (1 - daily_stop_pct/100):
                continue
            entry = float(row.open)
            # Approximate 8-pip stop; 1:RR target. This is a fixed research assumption.
            stop_pips = 8.0
            sl_dist = stop_pips * pip
            risk_cash = equity * risk_pct / 100
            pip_value = risk_cash / stop_pips if stop_pips else 0
            if sig == 1:
                entry += spread/2
                sl, tp = entry-sl_dist, entry+(stop_pips*rr*pip)
            else:
                entry -= spread/2
                sl, tp = entry+sl_dist, entry-(stop_pips*rr*pip)
            active = {"side":sig,"entry_time":row.time,"entry":entry,"sl":sl,"tp":tp,
                      "pip_value":pip_value,"spread_cost":spread_pips*pip_value,
                      "risk_cash":risk_cash,"stop_pips":stop_pips}
            day_count[day] += 1
    # Close any open trade at final close for accounting; marked as end-of-data.
    if active:
        last=d.iloc[-1]
        exit_price=float(last.close)
        gross=(exit_price-active["entry"])*active["side"]/pip*active["pip_value"]
        pnl=gross-active["spread_cost"]
        equity += pnl
        trades.append({**active,"exit_time":last.time,"exit":exit_price,"reason":"End of data","pnl":pnl,"equity":equity})
    t=pd.DataFrame(trades)
    return t, equity, max_dd, d

st.subheader("1. Load EUR/USD candle data")
st.write("Upload a CSV exported from a market-data provider. Use 1-minute candles for entry testing. Required headers: `time, open, high, low, close`.")
uploaded=st.file_uploader("Upload candle CSV", type=["csv"])
if uploaded is None:
    st.info("No data loaded. You can download the sample CSV below to check the required format; it is synthetic and must not be treated as market data.")
    sample=pd.DataFrame({
        "time":pd.date_range("2026-01-05 00:00", periods=120, freq="min", tz="UTC"),
        "open":1.0800+np.cumsum(np.random.default_rng(7).normal(0,0.00008,120)),
    })
    sample["close"]=sample.open+np.random.default_rng(8).normal(0,0.00005,120)
    sample["high"]=sample[["open","close"]].max(axis=1)+0.00004
    sample["low"]=sample[["open","close"]].min(axis=1)-0.00004
    st.download_button("Download synthetic sample CSV", sample.to_csv(index=False), "synthetic_sample_not_market_data.csv", "text/csv")
    st.stop()

try:
    raw=pd.read_csv(uploaded)
    data=prepare(raw)
except Exception as e:
    st.error(str(e))
    st.stop()

st.success(f"Loaded {len(data):,} candles from {data.time.min()} to {data.time.max()} (timestamps interpreted as UTC).")
with st.sidebar:
    st.header("Strategy settings")
    fast=st.number_input("Fast EMA", min_value=2, max_value=50, value=9)
    slow=st.number_input("Slow EMA", min_value=3, max_value=100, value=21)
    rsi_period=st.number_input("RSI period", min_value=2, max_value=50, value=14)
    risk_pct=st.number_input("Risk per trade (%)", min_value=0.05, max_value=1.0, value=0.25, step=0.05)
    rr=st.number_input("Reward-to-risk", min_value=0.5, max_value=3.0, value=1.5, step=0.25)
    spread=st.number_input("Assumed spread (pips)", min_value=0.0, max_value=5.0, value=1.2, step=0.1)
    max_trades=st.number_input("Maximum trades per day", min_value=1, max_value=20, value=3)
    daily_stop=st.number_input("Daily loss stop (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)
    starting=st.number_input("Starting simulated equity (USD)", min_value=100.0, max_value=100000.0, value=1000.0, step=100.0)
if fast >= slow:
    st.error("Fast EMA must be smaller than Slow EMA.")
    st.stop()

trades, final_equity, max_dd, enriched=backtest(data,int(fast),int(slow),int(rsi_period),float(risk_pct),float(rr),float(spread),int(max_trades),float(daily_stop),float(starting))
wins=int((trades.pnl>0).sum()) if len(trades) else 0
losses=int((trades.pnl<=0).sum()) if len(trades) else 0
win_rate=(wins/len(trades)*100) if len(trades) else 0
net=final_equity-starting
c1,c2,c3,c4=st.columns(4)
c1.metric("Simulated ending equity",f"${final_equity:,.2f}",f"{net:+,.2f} USD")
c2.metric("Closed trades",f"{len(trades)}")
c3.metric("Win rate",f"{win_rate:.1f}%")
c4.metric("Max drawdown",f"{max_dd:.2f}%")
st.subheader("2. Price and indicator view")
st.line_chart(enriched.set_index("time")[["close","ema_fast","ema_slow"]].tail(500))
st.subheader("3. Trade ledger")
if len(trades):
    view=trades.copy()
    view["side"]=view.side.map({1:"BUY",-1:"SELL"})
    st.dataframe(view[["entry_time","side","entry","sl","tp","exit_time","exit","reason","pnl","equity"]],use_container_width=True)
    st.download_button("Download trade ledger CSV",trades.to_csv(index=False),"paper_trade_ledger.csv","text/csv")
else:
    st.info("No trades met the strategy conditions in this dataset.")
st.subheader("4. Research checks")
if len(trades):
    gross_profit=trades.loc[trades.pnl>0,"pnl"].sum()
    gross_loss=abs(trades.loc[trades.pnl<0,"pnl"].sum())
    pf=gross_profit/gross_loss if gross_loss else (float("inf") if gross_profit else 0)
    st.write(f"Profit factor: **{pf:.2f}**" if np.isfinite(pf) else "Profit factor: **Undefined (no losing trades)**")
    st.write(f"Average trade: **${trades.pnl.mean():.2f}** • Best: **${trades.pnl.max():.2f}** • Worst: **${trades.pnl.min():.2f}**")
else:
    st.write("Profit factor is unavailable until trades occur.")
st.caption("Model limitations: EMA cross signals are evaluated on completed bars and entered at the next bar open. Spread is a fixed estimate; slippage, commissions, swaps, latency, partial fills and changing spreads are not modelled. If SL and TP are both touched in one candle, the backtest assumes the stop-loss occurs first. This is a simplified research simulator, not a broker-grade execution model.")
