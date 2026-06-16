from models.sentiment_analyzer import get_stock_sentiment

print("Fetching news + running FinBERT...\n")
result = get_stock_sentiment("Reliance Industries", "RELIANCE")

print(f"Overall Sentiment : {result['overall']}")
print(f"Sentiment Score   : {result['score']} (range: -1 bearish to +1 bullish)")
print(f"Breakdown         : {result['breakdown']}")
print(f"\n=== HEADLINES ANALYSED ===")
for h in result["headlines"]:
    print(f"[{h['sentiment']}] ({h['confidence']}) {h['headline']}")