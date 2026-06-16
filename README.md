# Indian Stock Market Predictor

A full-stack application for analyzing and forecasting Indian NSE-listed stocks using machine learning and NLP-based sentiment analysis.

## Features

- Live NSE stock data including price, fundamentals, and OHLCV history
- LSTM-based 30-day price forecasting
- News sentiment analysis using FinBERT (Bullish / Bearish / Neutral classification)
- REST API backend built with FastAPI
- Interactive frontend dashboard built with React and Recharts

## Tech Stack

| Layer | Tools |
|---|---|
| Market Data | yfinance, NewsAPI |
| Machine Learning | LSTM (Keras / TensorFlow) |
| NLP | FinBERT (HuggingFace Transformers) |
| Backend | FastAPI, Python |
| Frontend | React, Recharts |

## Project Structure

```
indian-stock-predictor/
├── backend/
│   ├── api/          # FastAPI route handlers
│   ├── data/         # Stock data fetching layer
│   ├── models/       # LSTM model and sentiment analyzer
│   └── utils/        # Shared utilities
└── frontend/         # React application
```

## Getting Started

### Prerequisites

- Python 3.9 or higher
- Node.js 18 or higher
- A free NewsAPI key from https://newsapi.org

### Backend Setup

```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

Create a `.env` file inside the `backend/` directory:

```
NEWS_API_KEY=your_newsapi_key_here
```

Run the backend server:

```bash
uvicorn api.main:app --reload
```

### Frontend Setup

```bash
cd frontend
npm install
npm start
```

The application will be available at `http://localhost:3000`.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/stock/{ticker}` | Fetch live stock data and fundamentals |
| GET | `/stock/{ticker}/predict` | Get 30-day LSTM price forecast |
| GET | `/stock/{ticker}/sentiment` | Get FinBERT news sentiment analysis |
| GET | `/search?q={query}` | Search NSE stocks by name or ticker |

## Status

Under active development.