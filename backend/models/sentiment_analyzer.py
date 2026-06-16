from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from newsapi import NewsApiClient
from dotenv import load_dotenv
import os
import torch

load_dotenv()

# Load FinBERT once at module level (avoids reloading on every request)
print("Loading FinBERT model...")
MODEL_NAME = "ProsusAI/finbert"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model=model,
    tokenizer=tokenizer,
    device=-1  # CPU
)
print("FinBERT ready.")


def fetch_news_headlines(company_name: str, ticker: str) -> list[str]:
    """Fetch recent English financial news headlines for a stock."""
    api_key = os.getenv("NEWS_API_KEY")
    if not api_key:
        raise ValueError("NEWS_API_KEY not set in .env")

    newsapi = NewsApiClient(api_key=api_key)

    # Search by company name for better results
    response = newsapi.get_everything(
        q=f"{company_name} OR {ticker} stock India",
        language="en",
        sort_by="publishedAt",
        page_size=20
    )

    headlines = []
    for article in response.get("articles", []):
        title = article.get("title", "")
        if title and "[Removed]" not in title:
            headlines.append(title)

    return headlines[:15]  # cap at 15 headlines


def analyze_sentiment(headlines: list[str]) -> dict:
    """
    Run FinBERT on headlines, return aggregate sentiment.
    FinBERT labels: positive, negative, neutral
    """
    if not headlines:
        return {
            "overall": "Neutral",
            "score": 0.0,
            "breakdown": {"positive": 0, "negative": 0, "neutral": 0},
            "headlines": []
        }

    results = sentiment_pipeline(headlines, truncation=True, max_length=512)

    breakdown = {"positive": 0, "negative": 0, "neutral": 0}
    scored_headlines = []

    for headline, result in zip(headlines, results):
        label = result["label"].lower()
        score = result["score"]
        breakdown[label] += 1
        scored_headlines.append({
            "headline": headline,
            "sentiment": label.capitalize(),
            "confidence": round(score, 3)
        })

    total = len(headlines)
    # Weighted sentiment score: +1 positive, -1 negative, 0 neutral
    sentiment_score = round(
        (breakdown["positive"] - breakdown["negative"]) / total, 3
    )

    if sentiment_score > 0.1:
        overall = "Bullish"
    elif sentiment_score < -0.1:
        overall = "Bearish"
    else:
        overall = "Neutral"

    return {
        "overall": overall,
        "score": sentiment_score,
        "breakdown": breakdown,
        "headlines": scored_headlines
    }


def get_stock_sentiment(company_name: str, ticker: str) -> dict:
    """Main function — fetch news and analyse sentiment."""
    headlines = fetch_news_headlines(company_name, ticker)
    return analyze_sentiment(headlines)