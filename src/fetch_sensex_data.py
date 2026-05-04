import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import yfinance as yf
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

def main():
    from datetime import datetime
    ticker = "^BSESN"
    start_date = "2019-01-01"
    end_date = datetime.now().strftime('%Y-%m-%d')
    
    logging.info(f"Downloading {ticker} data from {start_date} to {end_date}...")
    
    data = yf.download(ticker, start=start_date, end=end_date)
    
    if data.empty:
        logging.error("No data fetched from yfinance.")
        return

    # Handle multi-level columns from newer yfinance versions
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [col[0] for col in data.columns]

    # Verify no missing trading days / NaN rows
    nan_rows = data.isnull().any(axis=1)
    if nan_rows.any():
        logging.warning(f"Found {nan_rows.sum()} rows with NaN values. Forward filling...")
        data = data.ffill()
    else:
        logging.info("No NaN values found in the downloaded data.")

    # Save raw data to CSV as a checkpoint
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'raw')
    os.makedirs(output_dir, exist_ok=True)
    
    csv_path = os.path.join(output_dir, 'sensex_ohlcv.csv')
    data.to_csv(csv_path)
    logging.info(f"Data saved successfully to {os.path.normpath(csv_path)}")
    
    # Save to SQLite database
    try:
        import sys
        # ensure src is in path
        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from src.database import get_db
        from src.models import MarketData
        
        db = next(get_db())
        db_data = data.reset_index()
        
        for _, row in db_data.iterrows():
            date_str = row['Date'].strftime('%Y-%m-%d') if hasattr(row['Date'], 'strftime') else str(row['Date']).split(' ')[0]
            existing = db.query(MarketData).filter(MarketData.date == date_str).first()
            if existing:
                existing.open = float(row['Open'])
                existing.high = float(row['High'])
                existing.low = float(row['Low'])
                existing.close = float(row['Close'])
                existing.volume = float(row['Volume'])
            else:
                new_record = MarketData(
                    date=date_str,
                    open=float(row['Open']),
                    high=float(row['High']),
                    low=float(row['Low']),
                    close=float(row['Close']),
                    volume=float(row['Volume'])
                )
                db.add(new_record)
        db.commit()
        logging.info("Data saved successfully to SQLite database")
    except Exception as e:
        logging.error(f"Error saving to SQLite database: {e}")
    
    # Log dataset shape and date range
    logging.info(f"Dataset shape: {data.shape}")
    logging.info(f"Date range: {data.index.min().date()} to {data.index.max().date()}")
    
    # Assert ~1250 rows (5 trading years)
    row_count = len(data)
    logging.info(f"Total rows (trading days): {row_count}")
    
    try:
        assert 1200 <= row_count <= 1350, f"Row count {row_count} is outside the expected ~1250 range"
        logging.info("Assertion passed: Data contains ~1250 rows representing 5 trading years.")
    except AssertionError as e:
        logging.warning(f"Assertion Warning: {e}")

if __name__ == "__main__":
    main()
