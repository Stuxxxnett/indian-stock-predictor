from data.stock_fetcher import get_stock_data

result = get_stock_data("RELIANCE")

print("=== FUNDAMENTALS ===")
for k, v in result["fundamentals"].items():
    if k != "summary":
        print(f"{k}: {v}")

print("\n=== LAST 5 PRICE RECORDS ===")
for row in result["price_history"][-5:]:
    print(row)