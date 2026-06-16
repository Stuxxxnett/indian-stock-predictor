import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

def get_stock_data(ticker: str):
    """
    Fetch live stock info + historical prices for an NSE stock.
    ticker example: "RELIANCE" (we append .NS for NSE automatically)
    """
    nse_ticker = f"{ticker.upper()}.NS"
    stock = yf.Ticker(nse_ticker)

    # --- Fundamentals ---
    info = stock.info
    fundamentals = {
        "name":             info.get("longName", "N/A"),
        "ticker":           ticker.upper(),
        "current_price":    info.get("currentPrice", info.get("regularMarketPrice", "N/A")),
        "market_cap":       info.get("marketCap", "N/A"),
        "pe_ratio":         info.get("trailingPE", "N/A"),
        "pb_ratio":         info.get("priceToBook", "N/A"),
        "dividend_yield":   info.get("dividendYield", "N/A"),
        "52_week_high":     info.get("fiftyTwoWeekHigh", "N/A"),
        "52_week_low":      info.get("fiftyTwoWeekLow", "N/A"),
        "volume":           info.get("volume", "N/A"),
        "avg_volume":       info.get("averageVolume", "N/A"),
        "sector":           info.get("sector", "N/A"),
        "industry":         info.get("industry", "N/A"),
        "summary":          info.get("longBusinessSummary", "N/A"),
    }

    # --- Historical Price Data (last 6 months) ---
    end_date = datetime.today()
    start_date = end_date - timedelta(days=180)
    history = stock.history(start=start_date, end=end_date)

    history.reset_index(inplace=True)
    history["Date"] = history["Date"].astype(str)

    price_history = history[["Date", "Open", "High", "Low", "Close", "Volume"]].to_dict(orient="records")

    return {
        "fundamentals": fundamentals,
        "price_history": price_history
    }


def search_nse_stocks(query: str):
    """
    Returns a small list of common NSE tickers matching the query.
    We'll expand this with a proper search in Stage 4.
    """
    common_stocks = {
        "RELIANCE": "Reliance Industries",
        "TCS": "Tata Consultancy Services",
        "INFY": "Infosys",
        "HDFCBANK": "HDFC Bank",
        "ICICIBANK": "ICICI Bank",
        "HINDUNILVR": "Hindustan Unilever",
        "SBIN": "State Bank of India",
        "BAJFINANCE": "Bajaj Finance",
        "WIPRO": "Wipro",
        "ADANIENT": "Adani Enterprises",
        "TATAMOTORS": "Tata Motors",
        "ONGC": "ONGC",
        "AXISBANK": "Axis Bank",
        "MARUTI": "Maruti Suzuki",
        "TITAN": "Titan Company",
        "SUNPHARMA": "Sun Pharmaceutical",
        "ULTRACEMCO": "UltraTech Cement",
        "NTPC": "NTPC",
        "POWERGRID": "Power Grid Corporation",
        "COALINDIA": "Coal India",
    }

    query = query.upper()
    results = [
        {"ticker": k, "name": v}
        for k, v in common_stocks.items()
        if query in k or query in v.upper()
    ]
    return results