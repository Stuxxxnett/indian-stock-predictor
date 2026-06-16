from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from data.stock_fetcher import get_stock_data, search_nse_stocks
from models.price_predictor import predict_next_30_days
from models.sentiment_analyzer import get_stock_sentiment

app = FastAPI(title="Indian Stock Predictor API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "ok", "message": "Indian Stock Predictor API is running"}


@app.get("/search")
def search_stocks(q: str):
    try:
        results = search_nse_stocks(q)
        return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stock/{ticker}")
def stock_overview(ticker: str):
    try:
        data = get_stock_data(ticker)
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stock/{ticker}/predict")
def stock_prediction(ticker: str):
    try:
        forecast = predict_next_30_days(ticker)
        return {"ticker": ticker.upper(), "forecast": forecast}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stock/{ticker}/sentiment")
def stock_sentiment(ticker: str, company_name: str = ""):
    try:
        if not company_name:
            data = get_stock_data(ticker)
            company_name = data["fundamentals"]["name"]
        result = get_stock_sentiment(company_name, ticker)
        return {"ticker": ticker.upper(), "sentiment": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stock/{ticker}/full")
def stock_full(ticker: str):
    """
    Single endpoint that returns everything — 
    fundamentals + sentiment in one call.
    Frontend uses this for the main dashboard load.
    Prediction is fetched separately due to LSTM training time.
    """
    try:
        data = get_stock_data(ticker)
        company_name = data["fundamentals"]["name"]
        sentiment = get_stock_sentiment(company_name, ticker)
        return {
            "fundamentals": data["fundamentals"],
            "price_history": data["price_history"],
            "sentiment": sentiment
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))