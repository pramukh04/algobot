import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
import subprocess
import pandas as pd
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
import asyncio
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from apscheduler.schedulers.background import BackgroundScheduler
from src.database import get_db
from src.models import MarketData, NewsHeadline, DailySentiment

app = FastAPI(title="ALGOBOT Dashboard API")

# Setup paths
base_dir = os.path.dirname(os.path.abspath(__file__))

scheduler = BackgroundScheduler()

@app.on_event("startup")
async def startup_event():
    try:
        print("Auto-fetching news on startup...")
        subprocess.Popen([sys.executable, os.path.join(base_dir, "src", "fetch_news.py")])
        
        # Schedule background tasks
        scheduler.add_job(lambda: subprocess.Popen([sys.executable, os.path.join(base_dir, "src", "fetch_sensex_data.py")]), 'interval', hours=12)
        scheduler.add_job(lambda: subprocess.Popen([sys.executable, os.path.join(base_dir, "src", "fetch_news.py")]), 'interval', hours=1)
        scheduler.add_job(lambda: subprocess.Popen([sys.executable, os.path.join(base_dir, "src", "score_sentiment.py")]), 'interval', hours=2)
        scheduler.start()
        print("APScheduler started successfully.")
    except Exception as e:
        print(f"Startup fetch error: {e}")

# Mount static files
app.mount("/static", StaticFiles(directory=os.path.join(base_dir, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(base_dir, "templates"))

directories = {
    "raw": os.path.join(base_dir, "data", "raw"),
    "processed": os.path.join(base_dir, "data", "processed")
}

def load_data(filename):
    """Utility to load data from database or fallback to csv/json."""
    if filename in ["sensex_ohlcv.csv", "news_headlines.csv", "daily_sentiment.csv"]:
        db = next(get_db())
        try:
            if filename == "sensex_ohlcv.csv":
                records = db.query(MarketData).order_by(MarketData.date.asc()).all()
                if records: return [{"Date": r.date, "Open": r.open, "High": r.high, "Low": r.low, "Close": r.close, "Volume": r.volume} for r in records]
            elif filename == "news_headlines.csv":
                records = db.query(NewsHeadline).order_by(NewsHeadline.date.desc()).all()
                if records: return [{"Date": r.date, "Ticker": r.ticker, "Headline": r.headline, "Source": r.source} for r in records]
            elif filename == "daily_sentiment.csv":
                records = db.query(DailySentiment).order_by(DailySentiment.date.asc()).all()
                if records: return [{"Date": r.date, "Sentiment": r.sentiment} for r in records]
        except Exception as e:
            print(f"Database query error for {filename}: {e}")
            pass

    for folder_key in directories:
        folder_path = directories[folder_key]
        file_path = os.path.join(folder_path, filename)
        if os.path.exists(file_path):
            if filename.endswith(".csv"):
                df = pd.read_csv(file_path)
                # handle NaN values which break JSON standard
                df = df.fillna("")
                return df.to_dict(orient="records")
            elif filename.endswith(".json"):
                with open(file_path, "r") as f:
                    return json.load(f)
    return None

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/api/data/{filename}")
async def get_data(filename: str):
    data = load_data(filename)
    if data is not None:
        return JSONResponse(content={"status": "success", "data": data})
    return JSONResponse(content={"status": "error", "message": "File not found"}, status_code=404)

@app.websocket("/ws/market")
async def websocket_market(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = load_data("sensex_ohlcv.csv")
            if data:
                await websocket.send_json({"type": "market_update", "data": data[-1]})
            await asyncio.sleep(10)
    except WebSocketDisconnect:
        print("Market WebSocket disconnected")

@app.websocket("/ws/sentiment")
async def websocket_sentiment(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = load_data("daily_sentiment.csv")
            if data:
                await websocket.send_json({"type": "sentiment_update", "data": data[-1]})
            await asyncio.sleep(10)
    except WebSocketDisconnect:
        print("Sentiment WebSocket disconnected")

@app.post("/api/run-script/{script_name}")
async def run_script(script_name: str):
    script_path = os.path.join(base_dir, "src", script_name)
    if not os.path.exists(script_path):
        return JSONResponse(content={"status": "error", "message": f"Script {script_name} not found"}, status_code=404)
        
    try:
        # Run script asynchronously using subprocess
        result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
        if result.returncode == 0:
            return JSONResponse(content={
                "status": "success", 
                "stdout": result.stdout,
                "message": f"Successfully ran {script_name}"
            })
        else:
            return JSONResponse(content={
                "status": "error", 
                "stderr": result.stderr,
                "message": f"Error running {script_name}"
            })
    except Exception as e:
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=True)
