import os
import math
import logging
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except Exception:
    HAS_PLOTLY = False

# ---------------------------------------------------------
# Private, app-controlled yfinance cache (kept out of OneDrive / synced
# folders, which can corrupt the shared cache -> "database disk image is
# malformed"). If the shared cache breaks, close the app and delete
# %LOCALAPPDATA%\py-yfinance, then relaunch.
# ---------------------------------------------------------
_YF_CACHE = os.path.join(tempfile.gettempdir(), "yf_cache_markowitz")
try:
    os.makedirs(_YF_CACHE, exist_ok=True)
    yf.set_tz_cache_location(_YF_CACHE)
except Exception:
    pass

# Quieten yfinance's per-ticker "possibly delisted / no timezone found" chatter —
# failed symbols are retried and then simply skipped, so these are noise.
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

FREQ_PER_YEAR = {"Daily": 252, "Weekly": 52, "Monthly": 12}
FREQ_RULE = {"Daily": None, "Weekly": "W-FRI", "Monthly": "ME"}

# Investment horizon -> years of history, return frequency, and how often the
# walk-forward backtest rebalances (in return-periods) + a human label.
HORIZON_CFG = {
    "Weekly — short-term": {"years": 2, "freq": "Daily", "rebal": 5, "rebal_label": "weekly"},
    "Monthly — medium-term": {"years": 4, "freq": "Daily", "rebal": 21, "rebal_label": "monthly"},
    "Yearly — long-term": {"years": 8, "freq": "Weekly", "rebal": 52, "rebal_label": "yearly"},
}
AUTO_HOLDINGS = 25  # stocks auto-selected in Simple mode

# Market -> (broad index ticker, label) for the "beat the market" benchmark.
BENCHMARKS = {
    "United States — S&P 500": ("^GSPC", "S&P 500"),
    "United Kingdom — FTSE 350": ("^FTSE", "FTSE 100"),
    "Germany — HDAX": ("^GDAXI", "DAX"),
    "France — SBF 120": ("^FCHI", "CAC 40"),
    "Japan — Nikkei 225": ("^N225", "Nikkei 225"),
    "India — Nifty 500": ("^NSEI", "Nifty 50"),
    "Canada — S&P/TSX Composite": ("^GSPTSE", "S&P/TSX"),
    "Australia — S&P/ASX 200": ("^AXJO", "ASX 200"),
    "Hong Kong — Hang Seng Composite": ("^HSI", "Hang Seng"),
}


def lot_size_for(ticker):
    """Board-lot size for markets that don't trade single shares (approximate)."""
    t = (ticker or "").upper()
    if t.endswith(".T"):
        return 100      # Tokyo: 100-share units
    if t.endswith(".HK"):
        return 100      # Hong Kong: varies by stock; 100 is a common default
    return 1

# =========================================================
# MARKET / INDEX UNIVERSES
# =========================================================
MARKETS = {
    "United States — S&P 500": {"currency": "USD", "tickers": [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "TSLA", "BRK-B", "JPM",
        "V", "MA", "UNH", "HD", "PG", "JNJ", "XOM", "CVX", "KO", "PEP",
        "ABBV", "COST", "WMT", "BAC", "AVGO", "LLY", "MRK", "PFE", "ORCL", "CRM",
        "ADBE", "NFLX", "AMD", "INTC", "CSCO", "TMO", "ABT", "ACN", "MCD", "NKE",
        "DIS", "WFC", "VZ", "QCOM", "TXN", "IBM", "GE", "CAT", "BA", "GS",
        "AMGN", "HON", "UNP", "LOW", "SBUX", "BLK", "C", "AXP", "PM", "RTX",
        "INTU", "AMAT", "BKNG", "ISRG", "ADP", "MU", "LRCX", "GILD", "REGN", "VRTX",
        "MDLZ", "ADI", "PANW", "KLAC", "SNPS", "CDNS", "MRVL", "ORLY", "CSX", "DE",
        "MMM", "CB", "MO", "DUK", "SO", "PLD", "CI", "ELV", "BMY", "TJX",
        "SPGI", "SCHW", "T", "MMC", "GM", "F", "COP", "EOG", "SLB", "NEE"]},
    "United Kingdom — FTSE 350": {"currency": "GBP", "tickers": [
        "SHEL.L", "AZN.L", "HSBA.L", "ULVR.L", "BP.L", "GSK.L", "RIO.L", "DGE.L",
        "GLEN.L", "BATS.L", "LSEG.L", "REL.L", "NG.L", "VOD.L", "BARC.L", "LLOY.L",
        "PRU.L", "TSCO.L", "AAL.L", "NWG.L", "STAN.L", "BT-A.L", "IMB.L", "CPG.L",
        "RKT.L", "AV.L", "SSE.L", "BA.L", "LGEN.L", "ANTO.L", "NXT.L", "SGRO.L",
        "EXPN.L", "RR.L", "HLN.L", "BNZL.L", "SN.L", "WTB.L", "III.L", "ADM.L",
        "AHT.L", "IHG.L", "FRES.L", "SMIN.L", "PSN.L", "SVT.L", "UU.L", "WEIR.L",
        "PSON.L", "CNA.L", "SBRY.L", "KGF.L", "HWDN.L", "BDEV.L", "LAND.L", "BLND.L",
        "RMV.L", "ITRK.L", "MNDI.L", "DPLM.L", "HL.L", "PHNX.L", "HIK.L", "CCH.L",
        "SDR.L", "BKG.L", "SMT.L", "TW.L", "WPP.L", "AUTO.L", "ABF.L", "CTEC.L"]},
    "Germany — HDAX": {"currency": "EUR", "tickers": [
        "SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "AIR.DE", "MRK.DE", "MBG.DE", "BMW.DE",
        "VOW3.DE", "BAS.DE", "BAYN.DE", "ADS.DE", "DBK.DE", "IFX.DE", "DB1.DE", "MUV2.DE",
        "RWE.DE", "EOAN.DE", "DHL.DE", "HEN3.DE", "VNA.DE", "FRE.DE", "CON.DE", "DTG.DE",
        "PAH3.DE", "SHL.DE", "ZAL.DE", "HNR1.DE", "BEI.DE", "SY1.DE", "MTX.DE", "QIA.DE",
        "BNR.DE", "RHM.DE", "CBK.DE", "P911.DE", "HEI.DE", "FME.DE", "SRT3.DE", "PUM.DE",
        "LHA.DE", "TKA.DE", "HFG.DE", "EVK.DE", "FRA.DE", "G24.DE", "1COV.DE", "AIXA.DE",
        "SDF.DE", "UN01.DE", "WCH.DE", "LEG.DE", "CTS.DE", "KGX.DE", "NDA.DE", "TEG.DE"]},
    "France — SBF 120": {"currency": "EUR", "tickers": [
        "MC.PA", "OR.PA", "RMS.PA", "TTE.PA", "SAN.PA", "AIR.PA", "SU.PA", "AI.PA",
        "EL.PA", "BNP.PA", "CS.PA", "DG.PA", "SAF.PA", "BN.PA", "KER.PA", "STLAP.PA",
        "CAP.PA", "ENGI.PA", "GLE.PA", "ACA.PA", "DSY.PA", "LR.PA", "PUB.PA", "VIE.PA",
        "ML.PA", "RI.PA", "ORA.PA", "STMPA.PA", "HO.PA", "SGO.PA", "EN.PA", "VIV.PA",
        "CA.PA", "BVI.PA", "RNO.PA", "EDEN.PA", "ERF.PA", "SW.PA", "TEP.PA", "ALO.PA",
        "FR.PA", "AKE.PA", "FDJ.PA", "GET.PA", "COFA.PA", "RXL.PA", "SOI.PA", "AMUN.PA"]},
    "Japan — Nikkei 225": {"currency": "JPY", "tickers": [
        "7203.T", "6758.T", "6861.T", "8306.T", "9984.T", "6098.T", "9432.T", "7974.T",
        "8035.T", "6501.T", "4063.T", "6902.T", "8058.T", "8316.T", "4568.T", "9433.T",
        "6367.T", "7267.T", "6594.T", "8001.T", "4519.T", "6981.T", "8031.T", "7741.T",
        "6273.T", "9434.T", "6752.T", "6503.T", "7751.T", "8766.T", "8411.T", "8802.T",
        "4661.T", "9022.T", "2914.T", "4502.T", "6301.T", "7011.T", "6702.T", "4901.T",
        "6326.T", "5108.T", "8053.T", "6954.T", "7269.T", "7201.T", "6971.T", "4543.T",
        "4523.T", "6857.T", "7735.T", "4578.T", "9020.T", "9101.T", "5401.T", "3382.T",
        "9983.T", "8267.T", "4452.T", "2802.T", "4507.T", "7013.T", "5020.T", "8604.T",
        "8750.T", "9501.T", "9531.T", "6146.T", "4689.T"]},
    "India — Nifty 500": {"currency": "INR", "tickers": [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "HINDUNILVR.NS",
        "BHARTIARTL.NS", "ITC.NS", "SBIN.NS", "LT.NS", "KOTAKBANK.NS", "AXISBANK.NS",
        "BAJFINANCE.NS", "ASIANPAINT.NS", "MARUTI.NS", "HCLTECH.NS", "SUNPHARMA.NS",
        "TITAN.NS", "WIPRO.NS", "ULTRACEMCO.NS", "NESTLEIND.NS", "TATAMOTORS.NS",
        "TATASTEEL.NS", "POWERGRID.NS", "NTPC.NS", "BAJAJFINSV.NS", "ADANIENT.NS",
        "ADANIPORTS.NS", "COALINDIA.NS", "JSWSTEEL.NS", "HINDALCO.NS", "GRASIM.NS",
        "TECHM.NS", "ONGC.NS", "BPCL.NS", "DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS",
        "BRITANNIA.NS", "EICHERMOT.NS", "HEROMOTOCO.NS", "BAJAJ-AUTO.NS", "INDUSINDBK.NS",
        "APOLLOHOSP.NS", "TATACONSUM.NS", "HDFCLIFE.NS", "SBILIFE.NS", "LTIM.NS",
        "M&M.NS", "SHRIRAMFIN.NS", "ADANIGREEN.NS", "DMART.NS", "PIDILITIND.NS",
        "GODREJCP.NS", "DABUR.NS", "HAVELLS.NS", "SIEMENS.NS", "BOSCHLTD.NS", "ABB.NS",
        "VEDL.NS", "AMBUJACEM.NS", "SHREECEM.NS", "BANKBARODA.NS", "PNB.NS", "CANBK.NS",
        "GAIL.NS", "IOC.NS", "DLF.NS", "TRENT.NS", "NAUKRI.NS", "INDIGO.NS",
        "MARICO.NS", "COLPAL.NS", "BERGEPAINT.NS", "ICICIPRULI.NS", "ICICIGI.NS",
        "MUTHOOTFIN.NS", "CHOLAFIN.NS", "TVSMOTOR.NS", "SRF.NS", "UPL.NS",
        "AUROPHARMA.NS", "LUPIN.NS", "TORNTPHARM.NS", "MPHASIS.NS", "PERSISTENT.NS"]},
    "Canada — S&P/TSX Composite": {"currency": "CAD", "tickers": [
        "RY.TO", "TD.TO", "ENB.TO", "CNQ.TO", "BNS.TO", "BMO.TO", "CP.TO", "CNR.TO",
        "TRP.TO", "SU.TO", "BCE.TO", "MFC.TO", "ATD.TO", "CM.TO", "SHOP.TO", "SLF.TO",
        "TRI.TO", "NTR.TO", "GIB-A.TO", "WCN.TO", "NA.TO", "IMO.TO", "PPL.TO", "FTS.TO",
        "WPM.TO", "AEM.TO", "ABX.TO", "POW.TO", "MG.TO", "CVE.TO", "T.TO", "BAM.TO",
        "CCO.TO", "DOL.TO", "L.TO", "QSR.TO", "MRU.TO", "SAP.TO", "TECK-B.TO", "FNV.TO",
        "GIL.TO", "CTC-A.TO", "WN.TO", "EMA.TO", "H.TO", "FM.TO", "IFC.TO", "OTEX.TO",
        "CSU.TO", "AGI.TO", "NPI.TO", "STN.TO", "TOU.TO", "ARX.TO", "KEY.TO", "CAE.TO"]},
    "Australia — S&P/ASX 200": {"currency": "AUD", "tickers": [
        "BHP.AX", "CBA.AX", "CSL.AX", "NAB.AX", "WBC.AX", "ANZ.AX", "WES.AX", "MQG.AX",
        "FMG.AX", "WOW.AX", "TLS.AX", "RIO.AX", "GMG.AX", "TCL.AX", "WDS.AX", "ALL.AX",
        "COL.AX", "STO.AX", "QBE.AX", "REA.AX", "ORG.AX", "SUN.AX", "AMC.AX", "RMD.AX",
        "JHX.AX", "COH.AX", "BXB.AX", "SCG.AX", "S32.AX", "IAG.AX", "MPL.AX", "ASX.AX",
        "XRO.AX", "WTC.AX", "PLS.AX", "NST.AX", "TWE.AX", "CPU.AX", "SGP.AX", "GPT.AX",
        "MGR.AX", "SHL.AX", "RHC.AX", "ALD.AX", "ORI.AX", "AGL.AX", "APA.AX", "SEK.AX",
        "CAR.AX", "REH.AX", "MIN.AX", "PME.AX", "EDV.AX", "QAN.AX", "BSL.AX", "JBH.AX",
        "SOL.AX", "IGO.AX", "LYC.AX", "WHC.AX", "VCX.AX", "BEN.AX", "BOQ.AX", "FPH.AX"]},
    "Hong Kong — Hang Seng Composite": {"currency": "HKD", "tickers": [
        "0700.HK", "9988.HK", "0939.HK", "1299.HK", "0941.HK", "3690.HK", "1810.HK",
        "0388.HK", "2318.HK", "0005.HK", "1398.HK", "0883.HK", "2628.HK", "0016.HK",
        "1211.HK", "0011.HK", "0002.HK", "0003.HK", "0001.HK", "0027.HK", "0175.HK",
        "1024.HK", "9618.HK", "9999.HK", "2020.HK", "2331.HK", "0669.HK", "1113.HK",
        "0288.HK", "0386.HK", "3968.HK", "0688.HK", "2688.HK", "1109.HK", "0762.HK",
        "0857.HK", "1088.HK", "2382.HK", "0968.HK", "2015.HK", "9868.HK", "3888.HK",
        "0981.HK", "1177.HK", "2269.HK", "0291.HK", "2319.HK", "1093.HK", "6690.HK",
        "0316.HK", "1928.HK", "0012.HK", "0006.HK", "0066.HK", "0017.HK", "1044.HK"]},
}

# =========================================================
# DATA DOWNLOAD
# =========================================================
def _download_batch(tickers, start, end):
    raw = yf.download(tickers=list(tickers), start=start, end=end,
                      auto_adjust=True, progress=False, group_by="column")
    if raw is None or raw.empty:
        return pd.DataFrame(), pd.DataFrame()

    def _extract(field):
        if isinstance(raw.columns, pd.MultiIndex):
            if field in raw.columns.get_level_values(0):
                out = raw[field].copy()
            else:
                return pd.DataFrame()
        else:
            if field in raw.columns:
                out = raw[[field]].copy()
                if len(tickers) == 1:
                    out.columns = [tickers[0]]
            else:
                return pd.DataFrame()
        if isinstance(out, pd.Series):
            out = out.to_frame(name=tickers[0])
        if isinstance(out.columns, pd.MultiIndex):
            out.columns = out.columns.get_level_values(-1)
        return out

    return _extract("Close"), _extract("Volume")


@st.cache_data(show_spinner=False)
def download_prices_volume(tickers, start, end, retries=2):
    """Download close+volume, retrying tickers that come back empty (recovers
    transient Yahoo rate-limit / hiccup failures rather than treating them as
    delisted). Genuinely unavailable symbols are simply left out."""
    close, volume = _download_batch(tickers, start, end)

    def _missing(cl):
        done = set(cl.columns) if not cl.empty else set()
        good = {c for c in done if not cl[c].dropna().empty}
        return [t for t in tickers if t not in good]

    missing = _missing(close)
    for _ in range(retries):
        if not missing:
            break
        c2, v2 = _download_batch(missing, start, end)
        if not c2.empty:
            for col in c2.columns:
                close[col] = c2[col]
            if not v2.empty:
                for col in v2.columns:
                    volume[col] = v2[col]
        missing = _missing(close)

    if not close.empty:
        close = close.dropna(how="all")
    return close, volume


@st.cache_data(show_spinner=False)
def get_series_close(ticker, start, end):
    """Download a single symbol's adjusted close as a Series (for index / FX)."""
    try:
        raw = yf.download(ticker, start=start, end=end, auto_adjust=True,
                          progress=False, group_by="column")
        if raw is None or raw.empty:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            if "Close" not in raw.columns.get_level_values(0):
                return None
            s = raw["Close"]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
        else:
            if "Close" not in raw.columns:
                return None
            s = raw["Close"]
        return s.dropna()
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def get_fx_series(native, report, start, end):
    """Time series of (report per native) FX rate; None if same currency/unavailable."""
    native = (native or "").upper().strip()
    report = (report or "").upper().strip()
    if not native or not report or native == report:
        return None
    s = get_series_close(f"{native}{report}=X", start, end)
    if s is not None and not s.empty:
        return s
    inv = get_series_close(f"{report}{native}=X", start, end)
    if inv is not None and not inv.empty:
        return 1.0 / inv
    return None


def rank_by_liquidity(close, volume, top_n):
    if close.empty:
        return []
    if volume is None or volume.empty:
        return close.count().sort_values(ascending=False).head(top_n).index.tolist()
    common = [c for c in close.columns if c in volume.columns]
    dv = (close[common] * volume[common]).median(axis=0, skipna=True)
    dv = dv.replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)
    return dv.head(top_n).index.tolist()


@st.cache_data(show_spinner=False)
def get_market_caps(tickers):
    caps = {}
    for t in tickers:
        try:
            fi = yf.Ticker(t).fast_info
            mc = None
            if fi:
                mc = fi.get("market_cap") or fi.get("marketCap")
            caps[t] = float(mc) if mc else np.nan
        except Exception:
            caps[t] = np.nan
    return caps


@st.cache_data(show_spinner=False)
def get_current_prices(tickers):
    """Latest available market price per ticker (live, one batched download)."""
    tickers = list(tickers)
    try:
        raw = yf.download(tickers, period="5d", auto_adjust=True, progress=False, group_by="column")
    except Exception:
        return {}
    if raw is None or raw.empty:
        return {}
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" not in raw.columns.get_level_values(0):
            return {}
        close = raw["Close"]
    else:
        if "Close" not in raw.columns:
            return {}
        close = raw[["Close"]]
        if len(tickers) == 1:
            close.columns = [tickers[0]]
    out = {}
    for t in tickers:
        try:
            s = close[t].dropna() if t in close.columns else pd.Series(dtype=float)
            out[t] = float(s.iloc[-1]) if len(s) else np.nan
        except Exception:
            out[t] = np.nan
    return out

# =========================================================
# RETURNS
# =========================================================
def to_returns(prices, freq, use_log):
    rule = FREQ_RULE[freq]
    px = prices if rule is None else prices.resample(rule).last()
    px = px.dropna(how="all")
    r = np.log(px).diff() if use_log else px.pct_change()
    return r.dropna()

# =========================================================
# COVARIANCE ESTIMATORS  (return ANNUALISED matrices)
# =========================================================
def nearest_psd(matrix, eps=1e-10):
    matrix = (matrix + matrix.T) / 2.0
    vals, vecs = np.linalg.eigh(matrix)
    vals = np.maximum(vals, eps)
    return vecs @ np.diag(vals) @ vecs.T


def ledoit_wolf_identity(X):
    """Ledoit-Wolf (2004) shrinkage of the sample covariance toward a scaled
    identity. X is a T x N matrix of (periodic) returns. Returns periodic cov."""
    X = np.asarray(X, dtype=float)
    t, n = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    S = (Xc.T @ Xc) / t
    m = np.trace(S) / n
    d2 = np.sum((S - m * np.eye(n)) ** 2) / n
    b_bar2 = 0.0
    for i in range(t):
        xi = Xc[i][:, None]
        diff = xi @ xi.T - S
        b_bar2 += np.sum(diff ** 2)
    b_bar2 = b_bar2 / (t ** 2) / n
    b2 = min(b_bar2, d2)
    a2 = d2 - b2
    shrink = b2 / d2 if d2 > 0 else 1.0
    sigma = shrink * m * np.eye(n) + (a2 / d2 if d2 > 0 else 0.0) * S
    return sigma


def _ewma_weights(t, halflife):
    lam = 0.5 ** (1.0 / max(halflife, 1e-9))
    w = lam ** np.arange(t - 1, -1, -1)
    return w / w.sum()


def estimate_cov(returns, method, freq_per_year):
    R = returns.values
    t = R.shape[0]
    if method == "Ledoit-Wolf shrinkage":
        cov_p = ledoit_wolf_identity(R)
    elif method == "Exponentially weighted":
        hl = max(t / 3.0, 5)
        w = _ewma_weights(t, hl)
        mu = np.average(R, axis=0, weights=w)
        Xc = R - mu
        cov_p = (Xc * w[:, None]).T @ Xc
    else:  # Sample
        cov_p = np.cov(R, rowvar=False)
    cov_annual = nearest_psd(np.atleast_2d(cov_p) * freq_per_year)
    return pd.DataFrame(cov_annual, index=returns.columns, columns=returns.columns)

# =========================================================
# EXPECTED-RETURN ESTIMATORS  (return ANNUALISED Series)
# =========================================================
def estimate_mu(returns, method, freq_per_year, rf, cov_annual=None, market_caps=None):
    cols = list(returns.columns)
    R = returns.values
    t, n = R.shape
    hist = returns.mean().values * freq_per_year  # annual historical mean

    if method == "Exponentially weighted":
        w = _ewma_weights(t, max(t / 3.0, 5))
        mu = np.average(R, axis=0, weights=w) * freq_per_year
    elif method == "James-Stein shrinkage":
        grand = float(np.mean(hist))
        denom = float(np.sum((hist - grand) ** 2))
        if cov_annual is not None:
            avg_var = float(np.mean(np.diag(np.asarray(cov_annual)))) / max(t, 1)
        else:
            avg_var = float(np.var(hist)) / max(t, 1)
        c = 0.0 if denom <= 0 else min(1.0, max(0.0, (n - 2) * avg_var / denom))
        mu = grand + (1.0 - c) * (hist - grand)
    elif method == "CAPM equilibrium":
        Sigma = np.asarray(cov_annual, dtype=float)
        if market_caps is not None:
            caps = np.array([market_caps.get(t_, np.nan) for t_ in cols], dtype=float)
        else:
            caps = np.full(n, np.nan)
        if np.all(np.isfinite(caps)) and np.nansum(caps) > 0:
            w_mkt = caps / np.nansum(caps)
        else:
            w_mkt = np.repeat(1.0 / n, n)
        mkt_ret = float(w_mkt @ hist)
        mkt_var = float(w_mkt @ Sigma @ w_mkt)
        delta = (mkt_ret - rf) / mkt_var if mkt_var > 0 else 2.5
        if not np.isfinite(delta) or delta <= 0:
            delta = 2.5
        mu = rf + delta * (Sigma @ w_mkt)
    else:  # Historical mean
        mu = hist
    return pd.Series(mu, index=cols)

# =========================================================
# OPTIMIZATION
# =========================================================
def portfolio_stats(w, mu, cov, rf):
    w = np.asarray(w, dtype=float)
    ret = float(w @ mu)
    vol = math.sqrt(max(float(w @ cov @ w), 0.0))
    sharpe = (ret - rf) / vol if vol > 0 else np.nan
    return ret, vol, sharpe


def _downside_dev(w, R, target_period, freq_per_year):
    p = R @ w
    neg = np.minimum(p - target_period, 0.0)
    dd = math.sqrt(max(np.mean(neg ** 2), 1e-16))
    return dd * math.sqrt(freq_per_year)


def _cvar(w, R, alpha):
    p = R @ w
    losses = -p
    var = np.quantile(losses, alpha)
    tail = losses[losses >= var]
    return float(tail.mean()) if len(tail) else float(var)


def _stance_bounds(stance, cap, n):
    if stance == "Long only":
        return 0.0, cap, 1.0
    if stance == "Short only":
        return -cap, 0.0, -1.0
    return -cap, cap, 1.0  # long-short


def _solve(obj_fun, n, lb, ub, net, gross, seed_w=None):
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - net}]
    if gross is not None:
        cons.append({"type": "ineq", "fun": lambda w, g=gross: g - np.sum(np.abs(w))})
    bounds = tuple((lb, ub) for _ in range(n))
    starts = [np.clip(np.repeat(net / n, n), lb, ub)]
    if seed_w is not None:
        starts.append(np.clip(seed_w, lb, ub))
    best = None
    for x0 in starts:
        try:
            res = minimize(obj_fun, x0, method="SLSQP", bounds=bounds,
                           constraints=cons, options={"maxiter": 1000, "ftol": 1e-10})
        except Exception:
            continue
        if res.x is None:
            continue
        val = obj_fun(res.x)
        if np.isfinite(val) and (best is None or val < best[0]):
            best = (val, res.x)
    if best is None:
        raise ValueError("Optimisation failed to converge with the chosen constraints.")
    return best[1]


def _optimize_once(objective, mu, cov, R, rf, stance, cap, gross, alpha, freq_per_year):
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    n = len(mu)
    lb, ub, net = _stance_bounds(stance, cap, n)
    target_period = rf / freq_per_year

    if objective == "Min variance":
        obj = lambda w: float(w @ cov @ w)
    elif objective == "Max Sortino":
        obj = lambda w: -((w @ mu) - rf) / max(_downside_dev(w, R, target_period, freq_per_year), 1e-9)
    elif objective == "Min CVaR":
        obj = lambda w: _cvar(w, R, alpha)
    else:  # Max Sharpe
        obj = lambda w: -((w @ mu) - rf) / math.sqrt(max(w @ cov @ w, 1e-16))

    seed = None
    if objective in ("Max Sharpe", "Min variance"):
        try:
            inv = np.linalg.pinv(cov)
            raw = inv @ (mu - rf * np.ones(n)) if objective == "Max Sharpe" else inv @ np.ones(n)
            if abs(raw.sum()) > 1e-12:
                seed = raw / raw.sum() * net
        except Exception:
            seed = None
    return _solve(obj, n, lb, ub, net, gross, seed_w=seed)


def resample_stack(objective, mu, cov, rf, stance, max_weight, gross_limit,
                   alpha, freq_per_year, resample_n, seed=7):
    """Michaud resampling: return an array (n_draws x n_assets) of optimal weights
    from simulated histories. Its mean is the robust portfolio; its column std
    measures how stable each weight is."""
    cap = max_weight if max_weight is not None else 1.0
    mu_p = np.asarray(mu, dtype=float) / freq_per_year
    cov_p = nearest_psd(np.asarray(cov, dtype=float) / freq_per_year)
    t = 250
    acc = []
    for i in range(resample_n):
        rng = np.random.default_rng(seed + i)
        sim = rng.multivariate_normal(mu_p, cov_p, size=t)
        mu_hat = sim.mean(axis=0) * freq_per_year
        cov_hat = nearest_psd(np.cov(sim, rowvar=False) * freq_per_year)
        try:
            acc.append(_optimize_once(objective, mu_hat, cov_hat, sim, rf, stance,
                                      cap, gross_limit, alpha, freq_per_year))
        except Exception:
            continue
    if not acc:
        raise ValueError("Resampled optimisation failed on all draws.")
    return np.array(acc)


def optimize_portfolio(objective, mu, cov, R, rf, stance, max_weight, gross_limit,
                       alpha, freq_per_year, resample_n=0, seed=7):
    cap = max_weight if max_weight is not None else 1.0
    if resample_n and resample_n > 0:
        return resample_stack(objective, mu, cov, rf, stance, max_weight, gross_limit,
                              alpha, freq_per_year, resample_n, seed).mean(axis=0)
    return _optimize_once(objective, mu, cov, R, rf, stance, cap, gross_limit, alpha, freq_per_year)


def _min_var_at_target(mu, cov, lb, ub, net, gross, target):
    """Minimum-variance portfolio hitting a target expected return; None if infeasible."""
    n = len(mu)
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - net},
            {"type": "eq", "fun": lambda w, t=target: float(w @ mu) - t}]
    if gross is not None:
        cons.append({"type": "ineq", "fun": lambda w, g=gross: g - np.sum(np.abs(w))})
    bounds = tuple((lb, ub) for _ in range(n))
    starts = [np.clip(np.repeat(net / n, n), lb, ub)]
    best = None
    for x0 in starts:
        try:
            res = minimize(lambda w: float(w @ cov @ w), x0, method="SLSQP", bounds=bounds,
                           constraints=cons, options={"maxiter": 800, "ftol": 1e-11})
        except Exception:
            continue
        if res.x is None or not res.success:
            continue
        if abs(float(res.x @ mu) - target) > 1e-4 or abs(float(res.x.sum()) - net) > 1e-4:
            continue
        v = float(res.x @ cov @ res.x)
        if best is None or v < best[0]:
            best = (v, res.x)
    return None if best is None else best[1]


def efficient_frontier(mu, cov, rf, stance, max_weight, gross_limit, n_points=40):
    """Return dict of arrays describing the efficient frontier under the stance/constraints."""
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    n = len(mu)
    cap = max_weight if max_weight is not None else 1.0
    lb, ub, net = _stance_bounds(stance, cap, n)

    def _extreme(sign):
        try:
            return _solve(lambda w: -sign * float(w @ mu), n, lb, ub, net, gross_limit)
        except Exception:
            return None

    w_hi, w_lo = _extreme(1), _extreme(-1)
    r_hi = float(w_hi @ mu) if w_hi is not None else float(np.max(mu))
    r_lo = float(w_lo @ mu) if w_lo is not None else float(np.min(mu))
    lo, hi = min(r_lo, r_hi), max(r_lo, r_hi)
    if hi - lo < 1e-9:
        hi = lo + 1e-3

    rets, vols, sharpes, wts = [], [], [], []
    for tgt in np.linspace(lo, hi, n_points):
        w = _min_var_at_target(mu, cov, lb, ub, net, gross_limit, tgt)
        if w is None:
            continue
        r = float(w @ mu)
        v = math.sqrt(max(float(w @ cov @ w), 0.0))
        rets.append(r); vols.append(v)
        sharpes.append((r - rf) / v if v > 0 else np.nan)
        wts.append(w)
    return {"ret": np.array(rets), "vol": np.array(vols),
            "sharpe": np.array(sharpes), "weights": wts}

# =========================================================
# BACKTEST
# =========================================================
def perf_metrics(period_returns, freq_per_year, rf):
    pr = np.asarray(period_returns, dtype=float)
    if len(pr) == 0:
        return None
    growth = np.prod(1.0 + pr)
    ann_ret = growth ** (freq_per_year / len(pr)) - 1.0 if growth > 0 else -1.0
    ann_vol = pr.std(ddof=1) * math.sqrt(freq_per_year) if len(pr) > 1 else 0.0
    sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else np.nan
    eq = np.cumprod(1.0 + pr)
    peak = np.maximum.accumulate(eq)
    max_dd = float((eq / peak - 1.0).min())
    return {"ann_ret": ann_ret, "ann_vol": ann_vol, "sharpe": sharpe,
            "max_dd": max_dd, "equity": eq}


def _period_returns_of(series, freq, index):
    """Period returns of a price Series at `freq`, aligned to `index` (0 where missing)."""
    if series is None or len(series) == 0:
        return np.zeros(len(index))
    rule = FREQ_RULE[freq]
    ps = series if rule is None else series.resample(rule).last()
    r = ps.pct_change().dropna()
    return r.reindex(index).fillna(0.0).values


def run_backtest(prices, freq, use_log, er_method, cov_method, freq_per_year, rf,
                 stance, max_weight, gross_limit, objective, alpha,
                 tc_bps, borrow_bps, train_frac, market_caps, resample_n,
                 rebalance_periods=21, rebal_label="periodic",
                 bench_prices=None, fx_prices=None, bench_label="Index"):
    """Walk-forward backtest: starting after an initial training window, re-optimise
    every `rebalance_periods` periods using all data up to that point (expanding
    window) and hold those weights until the next rebalance. All returns are
    converted into the reporting currency using the FX path (fx_prices), and an
    index buy-and-hold (bench_prices) is included as a 'beat the market' benchmark."""
    R_est = to_returns(prices, freq, use_log)           # for estimation
    R_simple = to_returns(prices, freq, False)          # native realised P&L
    R_simple = R_simple.reindex(R_est.index).dropna()
    R_est = R_est.reindex(R_simple.index).dropna()
    T = len(R_est)
    if T < 24:
        return None
    start_i = int(T * train_frac)
    if start_i < 12 or (T - start_i) < 6:
        return None
    rebalance_periods = max(1, int(rebalance_periods))

    # FX path (report per native) and index path, aligned to R_simple.
    fx_ret = _period_returns_of(fx_prices, freq, R_simple.index)
    idx_ret = _period_returns_of(bench_prices, freq, R_simple.index)
    fx_applied = fx_prices is not None

    def to_report(native_arr, i0, i1):
        return (1.0 + np.asarray(native_arr)) * (1.0 + fx_ret[i0:i1]) - 1.0

    n = R_est.shape[1]
    prev_w = np.zeros(n)
    pnl, dates = [], []
    n_rebalances = 0
    turnover_sum = 0.0
    borrow_frac = borrow_bps / 1e4
    tc_frac = tc_bps / 1e4

    i = start_i
    while i < T:
        tr = R_est.iloc[:i]                              # expanding window
        try:
            cov_tr = estimate_cov(tr, cov_method, freq_per_year)
            mu_tr = estimate_mu(tr, er_method, freq_per_year, rf,
                                cov_annual=cov_tr.values, market_caps=market_caps)
            w = optimize_portfolio(objective, mu_tr.values, cov_tr.values, tr.values, rf,
                                   stance, max_weight, gross_limit, alpha, freq_per_year,
                                   resample_n=resample_n)
        except Exception:
            w = prev_w if n_rebalances > 0 else np.repeat(1.0 / n, n)

        turnover = float(np.sum(np.abs(w - prev_w)))
        turnover_sum += turnover
        n_rebalances += 1
        prev_w = w

        end_j = min(i + rebalance_periods, T)
        seg = (R_simple.iloc[i:end_j].values @ w).astype(float)      # native
        seg -= borrow_frac * float(np.sum(np.clip(-w, 0, None))) / freq_per_year
        if len(seg):
            seg[0] -= tc_frac * turnover
        pnl.extend(to_report(seg, i, end_j).tolist())               # -> reporting ccy
        dates.extend(list(R_simple.index[i:end_j]))
        i = end_j

    if not pnl:
        return None

    m = len(pnl)
    wb = np.repeat(1.0 / n, n)
    pb_native = R_simple.iloc[start_i:start_i + m].values @ wb
    pb = to_report(pb_native, start_i, start_i + m)                  # equal-weight, reporting ccy

    strat = perf_metrics(np.array(pnl), freq_per_year, rf)
    bench = perf_metrics(pb, freq_per_year, rf)

    index_perf = None
    if bench_prices is not None and np.any(idx_ret[start_i:start_i + m] != 0):
        idx_report = to_report(idx_ret[start_i:start_i + m], start_i, start_i + m)
        index_perf = perf_metrics(idx_report, freq_per_year, rf)

    return {"strat": strat, "bench": bench, "index": index_perf, "index_label": bench_label,
            "dates": pd.DatetimeIndex(dates), "fx_applied": fx_applied,
            "train_start": R_est.index[0], "split_date": R_est.index[start_i],
            "n_test": m, "n_train": start_i,
            "n_rebalances": n_rebalances, "rebal_label": rebal_label,
            "avg_turnover": turnover_sum / max(n_rebalances, 1)}

# =========================================================
# METADATA + CURRENCY / FX
# =========================================================
def infer_currency_from_suffix(ticker: str):
    ticker = (ticker or "").upper().strip()
    suffix_map = {".L": "GBP", ".T": "JPY", ".NS": "INR", ".BO": "INR", ".HK": "HKD",
                  ".TO": "CAD", ".V": "CAD", ".AX": "AUD", ".NZ": "NZD", ".SI": "SGD",
                  ".KS": "KRW", ".KQ": "KRW", ".SS": "CNY", ".SZ": "CNY", ".AS": "EUR",
                  ".PA": "EUR", ".MI": "EUR", ".DE": "EUR", ".MC": "EUR", ".SW": "CHF",
                  ".OL": "NOK", ".CO": "DKK", ".ST": "SEK", ".HE": "EUR", ".JO": "ZAR",
                  ".MX": "MXN"}
    for suffix, ccy in suffix_map.items():
        if ticker.endswith(suffix):
            return ccy
    if "." not in ticker:
        return "USD"
    return None


@st.cache_data(show_spinner=False)
def get_ticker_meta(ticker):
    tk = yf.Ticker(ticker)
    meta = {"currency": None, "exchange": None, "name": None}
    try:
        fi = getattr(tk, "fast_info", None)
        if fi:
            meta["currency"] = fi.get("currency") or meta["currency"]
            meta["exchange"] = fi.get("exchange") or meta["exchange"]
    except Exception:
        pass
    try:
        info = tk.info
        meta["currency"] = meta["currency"] or info.get("currency")
        meta["exchange"] = meta["exchange"] or info.get("exchange")
        meta["name"] = info.get("shortName") or info.get("longName") or meta["name"]
    except Exception:
        pass
    if not meta["currency"]:
        meta["currency"] = infer_currency_from_suffix(ticker)
    meta["currency"] = (meta["currency"] or "").upper().strip() or None
    meta["exchange"] = meta["exchange"] or ""
    meta["name"] = meta["name"] or ""
    return meta


@st.cache_data(show_spinner=False)
def _last_close(symbol):
    try:
        df = yf.download(symbol, period="10d", interval="1d",
                         auto_adjust=True, progress=False, group_by="column")
        if df is None or df.empty:
            return np.nan
        if isinstance(df.columns, pd.MultiIndex):
            if "Close" not in df.columns.get_level_values(0):
                return np.nan
            s = df["Close"].dropna()
        else:
            if "Close" not in df.columns:
                return np.nan
            s = df["Close"].dropna()
        if len(s) == 0:
            return np.nan
        return float(s.iloc[-1].item() if hasattr(s.iloc[-1], "item") else s.iloc[-1])
    except Exception:
        return np.nan


def get_fx_rate(native_ccy, report_ccy):
    native_ccy = (native_ccy or "").upper().strip()
    report_ccy = (report_ccy or "").upper().strip()
    if not native_ccy:
        return np.nan, "Missing native currency", False
    if not report_ccy:
        return np.nan, "Missing reporting currency", False
    if native_ccy == report_ccy:
        return 1.0, "No conversion needed", True
    direct = f"{native_ccy}{report_ccy}=X"
    r = _last_close(direct)
    if pd.notna(r) and r > 0:
        return r, direct, True
    inverse = f"{report_ccy}{native_ccy}=X"
    r_inv = _last_close(inverse)
    if pd.notna(r_inv) and r_inv > 0:
        return 1.0 / r_inv, f"Inverse of {inverse}", True
    if native_ccy != "USD" and report_ccy != "USD":
        n_usd = _last_close(f"{native_ccy}USD=X")
        if not (pd.notna(n_usd) and n_usd > 0):
            usd_n = _last_close(f"USD{native_ccy}=X")
            if pd.notna(usd_n) and usd_n > 0:
                n_usd = 1.0 / usd_n
        r_usd = _last_close(f"{report_ccy}USD=X")
        if not (pd.notna(r_usd) and r_usd > 0):
            usd_r = _last_close(f"USD{report_ccy}=X")
            if pd.notna(usd_r) and usd_r > 0:
                r_usd = 1.0 / usd_r
        if pd.notna(n_usd) and n_usd > 0 and pd.notna(r_usd) and r_usd > 0:
            return n_usd / r_usd, f"USD bridge: {native_ccy}->USD and {report_ccy}->USD", True
    return np.nan, f"FX unavailable for {native_ccy}->{report_ccy}", False


def pretty_df(df, decimals_map=None):
    out = df.copy()
    decimals_map = decimals_map or {}
    for col, dec in decimals_map.items():
        if col in out.columns:
            def _fmt(x):
                if pd.isna(x):
                    return ""
                if isinstance(x, (int, float, np.integer, np.floating)):
                    return f"{float(x):,.{dec}f}"
                return x
            out[col] = out[col].apply(_fmt)
    return out


def monte_carlo_cloud(mu, cov, rf, stance, n_points=3000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(mu)
    rets, vols, sharpes = [], [], []
    for _ in range(n_points):
        if stance == "Long only":
            w = rng.random(n); w = w / w.sum()
        elif stance == "Short only":
            w = rng.random(n); w = -(w / w.sum())
        else:
            w = rng.normal(size=n); s = w.sum()
            if abs(s) < 1e-9:
                continue
            w = w / s
        r, v, sh = portfolio_stats(w, mu, cov, rf)
        rets.append(r); vols.append(v); sharpes.append(sh)
    return np.array(vols), np.array(rets), np.array(sharpes)


# =========================================================
# STREAMLIT UI  (guarded so the numeric core can be imported for testing)
# =========================================================
def _get_selected_points(event):
    if event is None:
        return []
    sel = None
    try:
        sel = event["selection"]
    except Exception:
        sel = getattr(event, "selection", None)
    if not sel:
        return []
    try:
        return sel["points"]
    except Exception:
        return getattr(sel, "points", []) or []


def render_frontier(res):
    fr = res["frontier"]
    usable = res["usable"]
    sigma = res["sigma"]; mu_vals = res["mu_vals"]
    port_vol = res["port_vol"]; port_ret = res["port_ret"]

    if len(fr["ret"]) == 0:
        st.info("Could not compute an efficient frontier for these settings.")
        return

    if not HAS_PLOTLY:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(fr["vol"] * 100, fr["ret"] * 100, "-o", color="#1f77b4", ms=4, label="Efficient frontier")
        ax.scatter(sigma * 100, mu_vals * 100, c="black", s=20, label="Individual stocks")
        ax.scatter([port_vol * 100], [port_ret * 100], c="red", s=160, marker="*", label="Optimal", zorder=5)
        ax.set_xlabel("Annual volatility (%)"); ax.set_ylabel("Annual return (%)")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        st.pyplot(fig)
        st.caption("Install Plotly for the interactive version: `pip install plotly`.")
        return

    left, right = st.columns([3, 1])
    with left:
        fig = go.Figure()
        # curve 0 = efficient frontier (the clickable trace)
        fig.add_trace(go.Scatter(
            x=fr["vol"] * 100, y=fr["ret"] * 100, mode="lines+markers", name="Efficient frontier",
            line=dict(color="#1f77b4", width=2),
            marker=dict(size=9, color=fr["sharpe"], colorscale="Viridis",
                        showscale=True, colorbar=dict(title="Sharpe")),
            hovertemplate="Return %{y:.2f}%<br>Volatility %{x:.2f}%<br>Sharpe %{marker.color:.2f}"
                          "<extra>click for allocation</extra>"))
        # background cloud
        if len(res["mc_vols"]):
            fig.add_trace(go.Scatter(
                x=res["mc_vols"] * 100, y=res["mc_rets"] * 100, mode="markers",
                name="Random portfolios", marker=dict(size=3, color="rgba(150,150,150,0.35)"),
                hoverinfo="skip", showlegend=True))
        # individual stocks
        fig.add_trace(go.Scatter(
            x=sigma * 100, y=mu_vals * 100, mode="markers", name="Individual stocks",
            marker=dict(color="black", size=7), text=usable,
            hovertemplate="%{text}<br>Return %{y:.2f}%<br>Vol %{x:.2f}%<extra></extra>"))
        # optimal portfolio
        fig.add_trace(go.Scatter(
            x=[port_vol * 100], y=[port_ret * 100], mode="markers", name="Your optimal portfolio",
            marker=dict(color="red", size=18, symbol="star"),
            hovertemplate="Optimal<br>Return %{y:.2f}%<br>Vol %{x:.2f}%<extra></extra>"))
        fig.update_layout(xaxis_title="Annual volatility (%)", yaxis_title="Annual return (%)",
                          height=500, margin=dict(l=10, r=10, t=30, b=10),
                          legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0))
        try:
            event = st.plotly_chart(fig, width='stretch', on_select="rerun",
                                    selection_mode="points", key="frontier_chart")
        except TypeError:
            st.plotly_chart(fig, width='stretch')
            event = None

    sel_idx = None
    for p in _get_selected_points(event):
        if p.get("curve_number") == 0:
            sel_idx = p.get("point_index", p.get("point_number"))
            break

    with right:
        st.markdown("**Portfolio detail**")
        if sel_idx is None:
            st.caption("Hover any point for its return & volatility. **Click a point on the blue "
                       "frontier** to see its exact allocation below.")
        else:
            sel_idx = int(sel_idx)
            st.metric("Annual return", f"{fr['ret'][sel_idx]*100:,.2f}%")
            st.metric("Annual volatility", f"{fr['vol'][sel_idx]*100:,.2f}%")
            st.metric("Sharpe", f"{fr['sharpe'][sel_idx]:,.2f}")
            if st.button("↩ Back to full chart"):
                st.session_state.pop("frontier_chart", None)
                st.rerun()

    if sel_idx is not None:
        sel_idx = int(sel_idx)
        w = np.asarray(fr["weights"][sel_idx])
        alloc = pd.DataFrame({"Ticker": usable, "WeightPct": w * 100})
        alloc = alloc[np.abs(alloc["WeightPct"]) > 1e-4].sort_values("WeightPct", ascending=False)
        st.markdown(f"**Allocation of the selected frontier portfolio** — return "
                    f"{fr['ret'][sel_idx]*100:.2f}%, volatility {fr['vol'][sel_idx]*100:.2f}%, "
                    f"Sharpe {fr['sharpe'][sel_idx]:.2f}:")
        d1, d2 = st.columns([1, 1])
        with d1:
            st.dataframe(pretty_df(alloc, {"WeightPct": 2}), hide_index=True, width='stretch')
        with d2:
            a2 = alloc.sort_values("WeightPct")
            figb, axb = plt.subplots(figsize=(5, max(2.5, 0.3 * len(a2))))
            axb.barh(a2["Ticker"], a2["WeightPct"],
                     color=["#2ca02c" if x >= 0 else "#d62728" for x in a2["WeightPct"]])
            axb.axvline(0, color="black", lw=0.7); axb.set_xlabel("Weight (%)"); axb.grid(alpha=0.3, axis="x")
            st.pyplot(figb)


def _render_backtest(res, bt):
    bc = res["base_currency"]; total_capital = res["total_capital"]
    ret_freq = res["ret_freq"]; freq_per_year = res["freq_per_year"]
    s, b = bt["strat"], bt["bench"]
    idx = bt.get("index"); idx_label = bt.get("index_label", "Index")
    test_start, test_end = bt["dates"][0], bt["dates"][-1]
    yrs = bt["n_test"] / freq_per_year
    strat_final = total_capital * float(s["equity"][-1])
    strat_pnl = strat_final - total_capital
    strat_ret_tot = strat_final / total_capital - 1.0 if total_capital else 0.0
    bench_final = total_capital * float(b["equity"][-1])
    bench_pnl = bench_final - total_capital
    idx_final = total_capital * float(idx["equity"][-1]) if idx else None

    reb = bt.get("rebal_label", "periodic")
    n_reb = bt.get("n_rebalances", 1)
    turn = bt.get("avg_turnover", 0.0)
    fx_note = (" Returns are converted into your reporting currency including exchange-rate moves."
               if bt.get("fx_applied") else "")
    st.caption(
        f"Walk-forward test — after an initial {bt['n_train']} {ret_freq.lower()} periods "
        f"(up to {bt['split_date'].date()}), the portfolio was re-optimised **{reb}** using only data "
        f"available at each point, held until the next rebalance: {n_reb} rebalances across "
        f"{bt['n_test']} out-of-sample periods (~{yrs:.1f} yrs), {test_start.date()} to "
        f"{test_end.date()}. Trading costs charged on turnover (avg {turn*100:,.0f}% per rebalance); "
        f"borrow costs included.{fx_note}")

    beat_market = ""
    if idx is not None:
        diff = strat_final - idx_final
        beat_market = (f" Just buying the {idx_label} index would have become {idx_final:,.0f} {bc}, so "
                       f"the strategy {'beat' if diff >= 0 else 'lagged'} the market by "
                       f"{abs(diff):,.0f} {bc}.")
    st.markdown(
        f"**In plain terms:** running this {reb}-rebalanced strategy, your {total_capital:,.0f} {bc} "
        f"would have become **{strat_final:,.0f} {bc}** — a {'profit' if strat_pnl >= 0 else 'loss'} of "
        f"**{strat_pnl:+,.0f} {bc} ({strat_ret_tot*100:+,.1f}%)** over ~{yrs:.1f} years.{beat_market}")

    bcols = st.columns(4)
    bcols[0].metric(f"Test P&L ({bc})", f"{strat_pnl:+,.0f}", delta=f"{strat_ret_tot*100:+,.1f}% total")
    bcols[1].metric("Final value", f"{strat_final:,.0f}",
                    delta=(f"vs {idx_final:,.0f} {idx_label}" if idx else f"vs {bench_final:,.0f} eq-wt"))
    bcols[2].metric("Return per year", f"{s['ann_ret']*100:,.2f}%",
                    delta=(f"{(s['ann_ret']-idx['ann_ret'])*100:+,.2f}% vs {idx_label}" if idx
                           else f"{(s['ann_ret']-b['ann_ret'])*100:+,.2f}% vs eq-wt"))
    bcols[3].metric("Worst drop (drawdown)", f"{s['max_dd']*100:,.1f}%")

    fig4, ax4 = plt.subplots(figsize=(9, 4))
    ax4.plot(bt["dates"], total_capital * s["equity"],
             label=f"Optimised ({reb}-rebalanced)", color="#1f77b4", lw=1.9)
    if idx is not None:
        ax4.plot(bt["dates"], total_capital * idx["equity"],
                 label=f"{idx_label} (buy & hold the market)", color="#d62728", lw=1.5)
    ax4.plot(bt["dates"], total_capital * b["equity"], label="Equal-weight of same stocks",
             color="#888", lw=1.2, ls="--")
    ax4.axhline(total_capital, color="black", lw=0.6)
    ax4.set_ylabel(f"Portfolio value ({bc})")
    ax4.set_title(f"Out-of-sample value of {total_capital:,.0f} {bc} "
                  f"({test_start.date()} → {test_end.date()})")
    ax4.legend(loc="best", fontsize=9); ax4.grid(alpha=0.3)
    st.pyplot(fig4)

    cols = {"Metric": ["Final value", "Profit / loss", "Total return", "Return per year",
                       "Volatility per year", "Sharpe", "Worst drawdown"],
            f"Optimised ({bc})": [f"{strat_final:,.0f}", f"{strat_pnl:+,.0f}", f"{strat_ret_tot*100:+,.1f}%",
                                  f"{s['ann_ret']*100:,.2f}%", f"{s['ann_vol']*100:,.2f}%",
                                  f"{s['sharpe']:,.2f}", f"{s['max_dd']*100:,.1f}%"]}
    if idx is not None:
        cols[f"{idx_label} (market)"] = [f"{idx_final:,.0f}", f"{idx_final-total_capital:+,.0f}",
                                         f"{(idx_final/total_capital-1)*100:+,.1f}%",
                                         f"{idx['ann_ret']*100:,.2f}%", f"{idx['ann_vol']*100:,.2f}%",
                                         f"{idx['sharpe']:,.2f}", f"{idx['max_dd']*100:,.1f}%"]
    cols[f"Equal-weight ({bc})"] = [f"{bench_final:,.0f}", f"{bench_pnl:+,.0f}",
                                    f"{(bench_final/total_capital-1)*100:+,.1f}%",
                                    f"{b['ann_ret']*100:,.2f}%", f"{b['ann_vol']*100:,.2f}%",
                                    f"{b['sharpe']:,.2f}", f"{b['max_dd']*100:,.1f}%"]
    st.dataframe(pd.DataFrame(cols), hide_index=True, width='stretch')


def render_results(res):
    bc = res["base_currency"]
    weights = res["weights"]

    st.subheader("2) Optimal portfolio")
    if res.get("universe_note"):
        st.caption(res["universe_note"])
    st.caption(res["settings_caption"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expected annual return", f"{res['port_ret']*100:,.2f}%",
              delta=f"{-res['borrow_cost_annual']*100:,.2f}% borrow" if res["short_gross"] > 0 else None)
    m2.metric("Annual volatility", f"{res['port_vol']*100:,.2f}%")
    m3.metric("Sharpe ratio", f"{res['port_sharpe']:,.2f}")
    m4.metric("Names held", f"{int(np.sum(np.abs(weights) > 1e-4))}")
    st.caption(res["exposure_caption"])
    st.dataframe(pretty_df(res["weights_df"], {"AnnualReturn": 4, "AnnualVolatility": 4,
                                               "Weight": 4, "WeightPct": 2,
                                               "Weight ± (resampled)": 2}),
                 hide_index=True, width='stretch')
    if res.get("has_stability"):
        st.caption("‘Weight ± (resampled)’ shows how much each weight varied across the resampled "
                   "simulations — smaller = more stable/robust; larger = more sensitive to noise.")

    st.subheader("3) Interactive efficient frontier")
    st.caption("Each point is a possible portfolio. The blue curve is the efficient frontier — the "
               "highest return for each level of risk. Hover for return & volatility; **click a point "
               "on the frontier** to see its exact allocation. The red star is your optimal portfolio.")
    render_frontier(res)

    if res["do_backtest"]:
        st.subheader("4) Out-of-sample walk-forward backtest")
        if res["bt"] is None:
            st.info("Not enough history for a reliable backtest — widen the date range or use a "
                    "higher return frequency.")
        else:
            _render_backtest(res, res["bt"])

    st.subheader("5) What to buy / sell now")
    st.caption("Share counts use the latest available market price (fetched live where possible, "
               "otherwise the last close in your history window). A negative share count means sell short.")
    st.dataframe(pretty_df(res["exec_df"][res["detail_cols"]], res["exec_fmt"]),
                 hide_index=True, width='stretch')
    lots = res["exec_df"]["LotSize"] if "LotSize" in res["exec_df"] else None
    lot_note = ""
    if lots is not None and (lots > 1).any():
        lot_note = (" This market trades in board lots (e.g. 100 shares), so share counts are rounded "
                    "down to whole lots.")
    st.caption(f"Unallocated cash after rounding to whole lots: {res['leftover_total']:,.2f} {bc}.{lot_note}")

    if res.get("capital_warn"):
        st.warning(f"**Your capital may be small for this portfolio.** {res.get('n_unaffordable', 0)} "
                   f"intended position(s) round down to zero shares at current prices (and/or a large "
                   f"share of your money is left unallocated). Consider investing more, choosing a market "
                   f"with lower-priced shares, or a broker offering fractional shares.")

    st.download_button("Download execution table (CSV)",
                       data=res["exec_df"].to_csv(index=False).encode("utf-8"),
                       file_name="markowitz_execution.csv", mime="text/csv")
    if res.get("fx_warn"):
        st.warning("Some tickers could not be converted into the reporting currency; their shares "
                   "are blank above.")

    # ---- Save / compare runs ----
    st.subheader("6) Save & compare runs")
    csave, cclear = st.columns([1, 1])
    with csave:
        if st.button("💾 Save this run for comparison"):
            saved = st.session_state.get("saved_runs", [])
            saved.append(res["run_summary"])
            st.session_state["saved_runs"] = saved[-10:]
    with cclear:
        if st.session_state.get("saved_runs") and st.button("Clear saved runs"):
            st.session_state.pop("saved_runs", None)
    saved = st.session_state.get("saved_runs", [])
    if saved:
        st.dataframe(pd.DataFrame(saved), hide_index=True, width='stretch')
    else:
        st.caption("Save a few runs (different markets, horizons, or strategies) to compare them "
                   "side by side here.")

    st.info("**Note on accuracy:** this optimises over each index's *current* constituents, so "
            "delisted or dropped companies never appear — a survivorship bias that tends to overstate "
            "historical returns. Estimates are historical, not a forecast; the out-of-sample backtest "
            "is the best available reality check.")


def main():
    st.set_page_config(page_title="Auto Markowitz Optimizer", layout="wide")
    st.title("Markowitz Portfolio Optimizer — pick a market, a stance, a budget")
    st.caption(
        "Pick a market, a strategy, your budget, and how long you want to hold. The app chooses the "
        "most liquid stocks for you, sets the right amount of history for your horizon, builds the best "
        "risk-adjusted portfolio, back-tests it out-of-sample, and shows exactly what you can buy with "
        "your money — no need to decide how many stocks."
    )

    st.subheader("1) Set up your portfolio")

    mode = st.radio("Mode", ["Simple (recommended)", "Advanced"], index=0, horizontal=True,
                    help="Simple asks only the essentials and uses well-tested defaults for the rest. "
                         "Advanced lets you choose estimation methods, objective, costs and validation.")

    colA, colB = st.columns(2)
    with colA:
        market_name = st.selectbox("Which market to trade", list(MARKETS.keys()), index=0)
    with colB:
        stance = st.selectbox("Strategy", ["Long only", "Short only", "Long-short (both)"], index=0,
                              help="Long only = buy names you expect to rise. Short only = bet against "
                                   "names you expect to fall. Long-short = do both at once.")

    col1, col2, col3 = st.columns(3)
    with col1:
        base_currency = st.selectbox("Your currency", ["USD", "EUR", "GBP", "JPY", "INR"], index=0)
    with col2:
        total_capital = st.number_input(f"Amount to invest ({base_currency})", min_value=0.0,
                                        value=100000.0, step=1000.0)
    with col3:
        horizon = st.selectbox("How long will you hold?", list(HORIZON_CFG.keys()), index=1,
                               help="Sets how much history is used and how returns are measured. "
                                    "Longer horizons use more history and steadier (weekly) returns "
                                    "for more reliable estimates.")

    hcfg = HORIZON_CFG[horizon]
    today = pd.Timestamp.today().normalize()
    auto_start = today - pd.DateOffset(years=hcfg["years"])
    auto_end = today

    rf_annual = st.number_input("Risk-free rate (annual, e.g. 0.04 = 4%)", value=0.04, step=0.005,
                                format="%.3f",
                                help="Return on a safe asset such as short-term government debt, used to "
                                     "judge risk-adjusted return. If you're unsure, leave it at 0.04.")

    # Recommended defaults — used as-is in Simple mode, editable in Advanced.
    objective = "Max Sharpe"; er_method = "James-Stein shrinkage"; cov_method = "Ledoit-Wolf shrinkage"
    ret_freq = hcfg["freq"]; use_log = True; cvar_alpha = 0.95
    tc_bps = 10.0; borrow_bps = 50.0; resample_n = 0
    do_backtest = True; train_frac = 0.7
    max_weight_pct = 100
    gross_pct = 200 if stance == "Long-short (both)" else None
    n_universe = len(MARKETS[market_name]["tickers"])
    n_holdings = min(AUTO_HOLDINGS, n_universe)
    start_date, end_date = auto_start, auto_end

    if mode == "Advanced":
        with st.expander("Advanced settings — universe, dates, estimation, objective, costs, validation",
                         expanded=True):
            u1, u2 = st.columns(2)
            with u1:
                n_holdings = st.slider("Number of stocks to hold", 5, min(60, n_universe),
                                       min(AUTO_HOLDINGS, n_universe), 1,
                                       help="How many of the most liquid names to hold. Chosen "
                                            "automatically in Simple mode.")
            with u2:
                custom_dates = st.checkbox("Use custom history dates", value=False,
                                           help="Off = dates set automatically from your horizon.")
            if custom_dates:
                d1, d2 = st.columns(2)
                with d1:
                    start_date = st.date_input("History start", auto_start)
                with d2:
                    end_date = st.date_input("History end", auto_end)
            g1, g2 = st.columns(2)
            with g1:
                max_weight_pct = st.slider("Max weight per stock (%)", 5, 100, 100, 5,
                                           help="Concentration limit. 100% = no cap.")
            with g2:
                if stance == "Long-short (both)":
                    gross_pct = st.slider("Max gross exposure (%)", 100, 300, 200, 10,
                                          help="Total long + short size per unit of net capital. "
                                               "200% = e.g. 150% long / 50% short.")
            a1, a2, a3 = st.columns(3)
            with a1:
                objective = st.selectbox("Optimisation goal",
                                         ["Max Sharpe", "Min variance", "Max Sortino", "Min CVaR"], index=0,
                                         help="Sharpe = best risk-adjusted return; Min variance = lowest "
                                              "risk; Sortino = penalise only downside; Min CVaR = smallest "
                                              "expected tail loss.")
                cvar_alpha = st.slider("CVaR confidence", 0.90, 0.99, 0.95, 0.01,
                                       help="Tail level for CVaR (0.95 = average of the worst 5% of periods).")
            with a2:
                er_method = st.selectbox("Return estimate",
                                         ["James-Stein shrinkage", "Historical mean",
                                          "Exponentially weighted", "CAPM equilibrium"], index=0,
                                         help="How future returns are estimated. Shrinkage/CAPM are far "
                                              "more stable than the raw historical mean.")
                cov_method = st.selectbox("Risk (covariance) estimate",
                                          ["Ledoit-Wolf shrinkage", "Sample", "Exponentially weighted"],
                                          index=0, help="Ledoit-Wolf shrinkage is more stable with many stocks.")
            with a3:
                ret_freq = st.selectbox("Return frequency", ["Daily", "Weekly", "Monthly"],
                                        index=["Daily", "Weekly", "Monthly"].index(hcfg["freq"]),
                                        help="Set automatically from your horizon; override here. "
                                             "Lower frequency = less noise, fewer observations.")
                use_log = st.checkbox("Use log returns", value=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                tc_bps = st.number_input("Transaction cost (bps)", 0.0, 500.0, 10.0, 1.0,
                                         help="One-off cost to build the book (10 bps = 0.10% of turnover).")
            with c2:
                borrow_bps = st.number_input("Short borrow cost (bps/yr)", 0.0, 2000.0, 50.0, 5.0,
                                             help="Annual fee to borrow shorted stock, in basis points.")
            with c3:
                resample_n = st.slider("Resampling draws (Michaud)", 0, 100, 0, 5,
                                       help="0 = off. Higher = sturdier weights but slower.")
            b1, b2 = st.columns(2)
            with b1:
                do_backtest = st.checkbox("Run out-of-sample backtest", value=True)
            with b2:
                train_frac = st.slider("Backtest training fraction", 0.5, 0.9, 0.7, 0.05,
                                       help="Share of history used to fit; the rest is the test.")

    top_n = n_holdings

    native_ccy = MARKETS[market_name]["currency"]
    if mode == "Simple (recommended)":
        st.caption(f"Universe: {market_name} ({native_ccy}, {n_universe} stocks). The app automatically "
                   f"picks the {top_n} most liquid, builds the best risk-adjusted portfolio from ~"
                   f"{hcfg['years']} years of {ret_freq.lower()} history, and shows exactly what you can "
                   f"buy with your {total_capital:,.0f} {base_currency}. Switch to Advanced to fine-tune.")
    else:
        st.caption(f"Universe: {market_name} — {native_ccy}, {n_universe} constituents. Ranks by "
                   f"liquidity and optimises the top {top_n}. Larger universes take longer to download.")

    # ---------------- RUN ----------------
    if st.button("Build portfolio", type="primary"):
        st.session_state.pop("res", None)
        if start_date >= end_date:
            st.error("History start must be earlier than history end.")
            st.stop()

        seed_tickers = MARKETS[market_name]["tickers"]
        with st.spinner("Downloading market data..."):
            close, volume = download_prices_volume(seed_tickers, start_date.strftime("%Y-%m-%d"),
                                                   end_date.strftime("%Y-%m-%d"))
        if close.empty:
            st.error(
                "No price data returned. Common causes:\n\n"
                "1. **Corrupted yfinance cache** (`DatabaseError: database disk image is malformed`). "
                "Close the app and run in PowerShell: "
                "`Remove-Item -Recurse -Force \"$env:LOCALAPPDATA\\py-yfinance\"`, then relaunch.\n\n"
                "2. **Rate-limited by Yahoo** (`Too Many Requests`). Wait a few minutes.\n\n"
                "3. **Outdated library**: `python -m pip install --upgrade yfinance curl_cffi`.\n\n"
                "See the terminal for the exact reason under 'Failed downloads'."
            )
            st.stop()

        top_tickers = rank_by_liquidity(close, volume, top_n)
        prices = close[[t for t in top_tickers if t in close.columns]].dropna()
        if prices.shape[1] < 2 or prices.empty:
            st.error("Could not assemble at least 2 liquid tickers with overlapping history. "
                     "Widen the date range or increase the number of stocks.")
            st.stop()

        usable = list(prices.columns)
        n_assets = len(usable)
        freq_per_year = FREQ_PER_YEAR[ret_freq]
        n_available = int(sum(1 for c in close.columns if not close[c].dropna().empty))
        universe_note = (f"Selected the {n_assets} most liquid of {n_available} stocks that downloaded "
                         f"successfully from {market_name} ({n_universe} in the index). "
                         + ("" if n_available >= n_universe else
                            f"{n_universe - n_available} symbol(s) were unavailable on Yahoo and skipped "
                            f"— this doesn't affect the optimisation."))

        max_weight = None if max_weight_pct >= 100 else max_weight_pct / 100.0
        gross_limit = (gross_pct / 100.0) if gross_pct is not None else None
        if max_weight is not None and max_weight * n_assets < 1.0 - 1e-9:
            st.error(f"Max weight per stock ({max_weight_pct}%) is too low for {n_assets} stocks. "
                     f"Raise it to at least {math.ceil(100 / n_assets)}% or add more stocks.")
            st.stop()

        returns = to_returns(prices, ret_freq, use_log)
        if returns.shape[0] < 10:
            st.error(f"Not enough {ret_freq.lower()} observations ({returns.shape[0]}) to estimate "
                     f"risk/return. Widen the date range or use a higher frequency.")
            st.stop()

        rf = float(rf_annual)
        market_caps = get_market_caps(usable) if er_method == "CAPM equilibrium" else None

        cov = estimate_cov(returns, cov_method, freq_per_year)
        mu = estimate_mu(returns, er_method, freq_per_year, rf,
                         cov_annual=cov.values, market_caps=market_caps)
        sigma = pd.Series(np.sqrt(np.diag(cov.values)), index=usable)

        st.session_state.pop("frontier_chart", None)
        settings_caption = (f"Objective: {objective} · Returns: {er_method} · Risk: {cov_method} · "
                            f"{ret_freq} {'log' if use_log else 'simple'} returns · rf {rf*100:,.2f}% · "
                            f"{'resampled x' + str(resample_n) if resample_n else 'single fit'}.")
        try:
            if resample_n and resample_n > 0:
                stack = resample_stack(objective, mu.values, cov.values, rf, stance, max_weight,
                                       gross_limit, cvar_alpha, freq_per_year, resample_n)
                weights = stack.mean(axis=0)
                wstd = stack.std(axis=0)
            else:
                weights = optimize_portfolio(objective, mu.values, cov.values, returns.values, rf,
                                             stance, max_weight, gross_limit, cvar_alpha, freq_per_year)
                wstd = None
        except Exception as e:
            st.error(f"Optimisation failed: {e}")
            st.stop()

        port_ret, port_vol, port_sharpe = portfolio_stats(weights, mu.values, cov.values, rf)
        gross = float(np.sum(np.abs(weights)))
        net = float(np.sum(weights))
        short_gross = float(np.sum(np.clip(-weights, 0, None)))
        borrow_cost_annual = (borrow_bps / 1e4) * short_gross
        tc_cost = (tc_bps / 1e4) * gross
        net_expected = port_ret - borrow_cost_annual

        exposure_caption = (f"Gross exposure {gross*100:,.0f}%, net {net*100:,.0f}%. "
                            f"Est. build cost {tc_cost*total_capital:,.0f} {base_currency} "
                            f"({tc_bps:.0f} bps of turnover); annual short-borrow cost "
                            f"{borrow_cost_annual*total_capital:,.0f} {base_currency}. "
                            f"Return after borrow ≈ {net_expected*100:,.2f}%. Negative weights are shorts.")
        wdf = {"Ticker": usable, "AnnualReturn": mu.values, "AnnualVolatility": sigma.values,
               "Weight": weights, "WeightPct": weights * 100}
        if wstd is not None:
            wdf["Weight ± (resampled)"] = wstd * 100
        weights_df = pd.DataFrame(wdf).sort_values("Weight", ascending=False)

        # ---- efficient frontier + feasible cloud ----
        with st.spinner("Computing efficient frontier..."):
            frontier = efficient_frontier(mu.values, cov.values, rf, stance, max_weight,
                                          gross_limit, n_points=40)
        mcv, mcr, mcs = monte_carlo_cloud(mu.values, cov.values, rf, stance, n_points=1500)

        start_str = start_date.strftime("%Y-%m-%d")
        end_str = end_date.strftime("%Y-%m-%d")

        # ---- walk-forward backtest (with FX + beat-the-market benchmark) ----
        bt = None
        if do_backtest:
            with st.spinner("Back-testing (walk-forward, vs the market)..."):
                bench_ticker, bench_lbl = BENCHMARKS.get(market_name, (None, "Index"))
                bench_prices = get_series_close(bench_ticker, start_str, end_str) if bench_ticker else None
                fx_prices = get_fx_series(native_ccy, base_currency, start_str, end_str)
                bt = run_backtest(prices, ret_freq, use_log, er_method, cov_method, freq_per_year,
                                  rf, stance, max_weight, gross_limit, objective, cvar_alpha,
                                  tc_bps, borrow_bps, train_frac, market_caps, min(resample_n, 10),
                                  rebalance_periods=hcfg["rebal"], rebal_label=hcfg["rebal_label"],
                                  bench_prices=bench_prices, fx_prices=fx_prices, bench_label=bench_lbl)

        # ---- execution table (current prices, FX, lot-rounded shares) ----
        execution_date = prices.index[-1]
        last_prices = prices.loc[execution_date]
        with st.spinner("Fetching current prices..."):
            cur_map = get_current_prices(usable)
        rows = []
        for i, ticker in enumerate(usable):
            meta = get_ticker_meta(ticker)
            tk_ccy = meta["currency"] or infer_currency_from_suffix(ticker) or ""
            fx_rate, fx_source, converted_ok = get_fx_rate(tk_ccy, base_currency)
            lot = lot_size_for(ticker)
            cur_native = cur_map.get(ticker, np.nan)
            if not (pd.notna(cur_native) and cur_native > 0):
                cur_native = float(last_prices[ticker]) if ticker in last_prices.index else np.nan
            alloc_base = float(weights[i] * total_capital)
            if pd.notna(fx_rate) and fx_rate > 0 and pd.notna(cur_native) and cur_native > 0:
                cur_report = cur_native * fx_rate
                alloc_native = alloc_base / fx_rate
                raw_units = int(math.floor(abs(alloc_native) / cur_native))
                units = (raw_units // lot) * lot                      # round down to whole lots
                shares = units * (1 if alloc_native >= 0 else -1)
                filled_report = shares * cur_native * fx_rate
                leftover_report = alloc_base - filled_report
            else:
                cur_report = alloc_native = shares = filled_report = leftover_report = np.nan
            rows.append({
                "Ticker": ticker, "Name": meta["name"] or "",
                "Side": "BUY" if weights[i] >= 0 else "SELL SHORT",
                "Exchange": meta["exchange"] or "", "NativeCurrency": tk_ccy or "UNKNOWN",
                "CurrentPrice": cur_native, f"CurrentPrice ({base_currency})": cur_report,
                "WeightPct": weights[i] * 100, f"Allocation ({base_currency})": alloc_base,
                "LotSize": lot, "Shares": shares, f"Cost ({base_currency})": filled_report,
                f"LeftoverCash ({base_currency})": leftover_report,
                "Converted": "YES" if converted_ok else "NO", "FXRate": fx_rate,
            })
        exec_df = pd.DataFrame(rows)
        detail_cols = ["Ticker", "Name", "Side", "Exchange", "NativeCurrency", "CurrentPrice",
                       f"CurrentPrice ({base_currency})", "WeightPct", f"Allocation ({base_currency})",
                       "LotSize", "Shares", f"Cost ({base_currency})", f"LeftoverCash ({base_currency})",
                       "Converted", "FXRate"]
        exec_fmt = {"CurrentPrice": 2, f"CurrentPrice ({base_currency})": 2, "WeightPct": 2,
                    f"Allocation ({base_currency})": 2, "LotSize": 0, "Shares": 0,
                    f"Cost ({base_currency})": 2, f"LeftoverCash ({base_currency})": 2, "FXRate": 6}
        leftover_total = exec_df[f"LeftoverCash ({base_currency})"].sum(skipna=True)
        fx_warn = not exec_df[exec_df["Converted"] == "NO"].empty

        # ---- small-capital detection ----
        intended = exec_df["WeightPct"].abs() > 0.5
        got_zero = intended & (exec_df["Shares"].fillna(0) == 0)
        n_unaffordable = int(got_zero.sum())
        capital_warn = (n_unaffordable >= max(1, int(0.30 * n_assets))) or \
                       (total_capital > 0 and leftover_total > 0.25 * total_capital)

        # ---- compact summary for save/compare ----
        run_summary = {
            "Market": market_name.split("—")[0].strip(), "Strategy": stance, "Horizon": horizon,
            "Objective": objective, "Exp.ret %": round(port_ret * 100, 2),
            "Vol %": round(port_vol * 100, 2), "Sharpe": round(port_sharpe, 2),
        }
        if bt is not None:
            run_summary["OOS ann.ret %"] = round(bt["strat"]["ann_ret"] * 100, 2)
            run_summary["OOS Sharpe"] = round(bt["strat"]["sharpe"], 2)

        st.session_state["res"] = {
            "base_currency": base_currency, "total_capital": total_capital, "usable": usable,
            "n_assets": n_assets, "freq_per_year": freq_per_year, "ret_freq": ret_freq,
            "weights": weights, "mu_vals": mu.values, "sigma": sigma.values,
            "port_ret": port_ret, "port_vol": port_vol, "port_sharpe": port_sharpe,
            "gross": gross, "net": net, "short_gross": short_gross,
            "borrow_cost_annual": borrow_cost_annual, "tc_cost": tc_cost,
            "settings_caption": settings_caption, "exposure_caption": exposure_caption,
            "universe_note": universe_note,
            "weights_df": weights_df, "has_stability": wstd is not None,
            "frontier": frontier, "mc_vols": mcv, "mc_rets": mcr, "mc_sharpes": mcs,
            "do_backtest": do_backtest, "bt": bt,
            "exec_df": exec_df, "detail_cols": detail_cols, "exec_fmt": exec_fmt,
            "leftover_total": leftover_total, "fx_warn": fx_warn,
            "capital_warn": capital_warn, "n_unaffordable": n_unaffordable,
            "run_summary": run_summary,
        }

    if "res" in st.session_state:
        render_results(st.session_state["res"])


if __name__ == "__main__":
    main()