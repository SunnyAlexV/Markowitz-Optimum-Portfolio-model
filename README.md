# Markowitz-Optimum-Portfolio-model
📈 Markowitz Optimum Portfolio Model

An interactive Streamlit web app that builds an optimal investment portfolio using Modern Portfolio Theory (Markowitz mean–variance optimisation). You choose a market, a strategy, a budget, and a holding horizon — the app selects the most liquid stocks, estimates returns and risk with robust statistical methods, optimises the portfolio, back-tests it out-of-sample against the market, and shows exactly what to buy with your money.

🔗 Live demo

https://markowitz-optimum-portfolio-model.streamlit.app/

On the free tier the app sleeps after inactivity and wakes automatically on your first visit (give it ~30 seconds to spin up).

✨ What it does

Give it three simple inputs and it does the rest:

Which market to trade — one large, reliable index per country.

Strategy — long-only, short-only, or long–short.

Budget + horizon — how much to invest and how long you plan to hold.

It then picks the most liquid stocks, builds the best risk-adjusted portfolio, validates it on data it never trained on, and hands you an executable trade list in your own currency.

🚀 Features

Simple by default, powerful when you want it

A Simple mode that asks only the essentials and applies best-practice defaults.

An Advanced mode exposing every estimation method, objective, cost, and validation knob.

Markets & universe

One big, reliable index per country: S&P 500, FTSE 350, DAX/HDAX, SBF 120, Nikkei 225, Nifty 500, S&P/TSX Composite, ASX 200, Hang Seng Composite.

Auto-selects the most liquid names — no need to decide how many stocks to hold.

Strategies & objectives

Long-only, short-only, or long–short (with a gross-exposure limit).

Optimisation goals: Max Sharpe, Min Variance, Max Sortino, Min CVaR.

Optional per-stock weight cap.

Robust estimation (this is where most optimizers go wrong)

Expected returns: James–Stein shrinkage, historical mean, exponentially weighted, or CAPM equilibrium.

Covariance: Ledoit–Wolf shrinkage, sample, or exponentially weighted.

Optional Michaud resampling with a per-weight stability measure.

The investment horizon automatically sets the history window and return frequency (weekly → 2y daily, monthly → 4y daily, yearly → 8y weekly).

Interactive efficient frontier

Plotly chart: hover any portfolio for its return/volatility, click a point on the frontier to see its exact allocation, with the tangency (optimal) portfolio marked.

Honest out-of-sample backtest

Walk-forward: re-optimises at your chosen horizon using only past data, holding each set of weights until the next rebalance.

Converts results into your reporting currency including FX moves.

Compares against buying and holding the actual market index and an equal-weight basket, with realistic transaction and short-borrow costs.

Executable output

Live prices, FX conversion, board-lot rounding (Japan/Hong Kong), leftover cash, and a small-capital warning; one-click CSV export.

Save & compare multiple runs side by side.

🛠️ Run it locally

# 1) clone
git clone https://github.com/<your-username>/Markowitz-Optimum-Portfolio-model.git
cd Markowitz-Optimum-Portfolio-model

# 2) install dependencies
pip install -r requirements.txt

# 3) launch
streamlit run "Markowitz portfolio.py"


Then open the URL it prints (usually http://localhost:8501).

Windows: if streamlit isn't found, use python -m streamlit run "Markowitz portfolio.py".

📦 Requirements

streamlit>=1.35
yfinance>=0.2.40
curl_cffi
pandas
numpy
scipy
matplotlib
plotly


🧭 How to use

Pick a market, a strategy, your currency, an amount, and a horizon.

(Optional) Open Advanced to change the objective, estimators, costs, or backtest settings.

Click Build portfolio.

Read the results: the optimal portfolio and metrics, the interactive efficient frontier, the out-of-sample backtest vs the market, and the exact buy/sell list for your budget.

🧠 How it works (in brief)

The optimiser needs two inputs: an expected return for each stock and a covariance matrix (each stock's volatility plus how stocks move together). Both are estimated from historical prices, with shrinkage applied so the result isn't dominated by noise. It then chooses portfolio weights that maximise the chosen objective (e.g. the Sharpe ratio) subject to your constraints.

Correlation is measured statistically from how stocks' returns co-move — and the optimiser favours low correlation, because combining assets that don't move together reduces overall risk (diversification). It is not a momentum strategy; the shrinkage deliberately pulls return estimates toward the average so the portfolio doesn't just chase recent winners.

📁 Project structure

.
├── Markowitz portfolio.py   # the Streamlit app (all logic)
├── requirements.txt         # dependencies
└── README.md


🧰 Tech stack

Python · Streamlit · yfinance · pandas · NumPy · SciPy · Matplotlib · Plotly

⚠️ Disclaimer

This is an educational and analytical tool, not financial advice. Expected returns are historical estimates, not forecasts, and back-tested performance does not guarantee future results. Market data comes from Yahoo Finance via yfinance and may be delayed or imperfect. The model ignores taxes, liquidity limits, and your personal circumstances. Always do your own research and consider consulting a licensed financial professional before investing.

📄 License

Released under the MIT License — free to use, modify, and share. (Add a LICENSE file if you want this to be official.)
