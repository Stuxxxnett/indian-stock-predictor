from models.price_predictor import predict_next_30_days

print("Training LSTM on RELIANCE... (takes ~30 seconds)")
results = predict_next_30_days("RELIANCE")

print("\n=== 30-DAY PRICE FORECAST ===")
for r in results:
    print(f"{r['date']}  →  ₹{r['predicted_price']}")