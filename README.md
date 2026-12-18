---
title: Voltage AI Pro V3
emoji: ⚡
colorFrom: green
colorTo: blue
sdk: streamlit
sdk_version: 1.41.1
app_file: app.py
pinned: false
---

# VOLTAGE AI PRO V3

Mobile-friendly technical-analysis dashboard.

## Features
- Mobile camera capture (`st.camera_input`) and gallery image upload
- Heuristic visual scan of red/green candle-like shapes in cropped chart screenshots (not exact OHLC extraction)
- CSV OHLC validation and demo data generator
- EMA 9/21/50/200, RSI 14, MACD, ATR, rolling volatility
- Heuristic candlestick patterns: Doji, Hammer, Shooting Star, Bullish/Bearish Engulfing
- Rule-based BUY / SELL / WAIT with transparent reasons
- Higher-timeframe trend confirmation when timestamped data is available
- Interactive candlestick + EMA + RSI + MACD chart
- Approximate support/resistance
- Walk-forward next-candle-open to close backtest
- Downloadable backtest and analysis history

## Deploy on Hugging Face
1. Create a new Space and choose **Streamlit**.
2. Upload `app.py`, `requirements.txt`, and `README.md`.
3. Wait for the build, then open the Space URL on mobile Chrome.

## CSV format
Required: `open, high, low, close`
Optional: `time` (or `date`, `datetime`, `timestamp`) and `volume`.

## Important
No live feed, broker integration, exact screenshot-to-OHLC extraction, or order execution. Camera screenshot analysis is a rough visual heuristic and may misread indicators, chart themes, or UI elements. Signals are rule-based educational analysis, not calibrated probabilities or financial advice. Backtesting omits spread, commissions, slippage, and execution constraints. Synthetic demo data is not live market data.
