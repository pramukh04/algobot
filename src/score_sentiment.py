import os
import pandas as pd
import torch
from transformers import pipeline
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

def map_score(label, score):
    """Convert FinBERT label and confidence to directional float."""
    if label.lower() == 'positive':
        return float(score)
    elif label.lower() == 'negative':
        return -float(score)
    return 0.0  # Neutral

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    news_path = os.path.join(base_dir, '..', 'data', 'raw', 'news_headlines.csv')
    price_path = os.path.join(base_dir, '..', 'data', 'raw', 'sensex_ohlcv.csv')
    processed_dir = os.path.join(base_dir, '..', 'data', 'processed')
    plots_dir = os.path.join(base_dir, '..', 'data', 'plots')
    
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    if not os.path.exists(news_path):
        logging.error("No news data found to score.")
        return

    # 1. Load Data
    news_df = pd.read_csv(news_path)
    # Ensure Date format
    news_df['Date'] = pd.to_datetime(news_df['Date']).dt.date
    
    # 2. Init FinBERT Pipeline
    logging.info("Loading FinBERT Pipeline...")
    # Use GPU if available
    device = 0 if torch.cuda.is_available() else -1 
    analyzer = pipeline(
        "sentiment-analysis", 
        model="ProsusAI/finbert", 
        device=device,
        truncation=True, 
        max_length=512
    )

    # 3. Score Each Headline
    logging.info(f"Scoring {len(news_df)} headlines...")
    sentiments = []
    
    # We will log the first 20 for manual verification as requested
    print("\n" + "=" * 60)
    print("MANUAL CHECK: TOP 20 HEADLINES VS SCORES")
    print("=" * 60)
    
    for idx, row in news_df.iterrows():
        headline = str(row['Headline'])
        try:
            result = analyzer(headline)[0]
            label = result['label']
            confidence = result['score']
            directional_score = map_score(label, confidence)
            
            if idx < 20: # Manually check 20 headlines
                # Fix encoding for Windows terminals
                clean_headline = headline[:80].encode('ascii', 'ignore').decode('ascii')
                print(f"[{label.upper():>8} | {directional_score:>6.2f}] {clean_headline}...")
            
            sentiments.append(directional_score) # Append only after successful processing

        except Exception as e:
            logging.error(f"Error processing headline at index {idx}: {e}")
            sentiments.append(0.0) # Fallback to neutral if any error occurs

    news_df['Sentiment'] = sentiments
    
    # Save the individual fully scored raw headlines as requested
    scored_raw_path = os.path.join(processed_dir, 'news_headlines_scored.csv')
    news_df.to_csv(scored_raw_path, index=False)
    logging.info(f"Saved individual scored headlines to {os.path.normpath(scored_raw_path)}")
    
    # 4. Group by Date & Ticker, Aggregate via Mean
    logging.info("Aggregating daily scores...")
    daily_scores = news_df.groupby(['Date', 'Ticker'])['Sentiment'].mean().reset_index()
    
    # 5. Overlap with Price Date Index
    logging.info("Aligning with OHLCV timeline...")
    price_df = pd.read_csv(price_path)
    price_df['Date'] = pd.to_datetime(price_df['Date']).dt.date
    
    # Create master timeframe df combining price dates and news dates
    # This ensures we don't lose recent news if price data isn't updated yet
    all_dates = sorted(list(set(price_df['Date'].unique()) | set(daily_scores['Date'].unique())))
    master_dates = pd.DataFrame({'Date': all_dates})
    
    # Since we are trading SENSEX broadly, we will just merge on Date regardless of Ticker for the plot.
    # We average all ticker sentiments per day together for the master SENSEX timeline
    index_daily_scores = daily_scores.groupby('Date')['Sentiment'].mean().reset_index()
    
    final_df = pd.merge(master_dates, index_daily_scores, on='Date', how='left')
    
    # Assign 0 for days with no news
    final_df['Sentiment'] = final_df['Sentiment'].fillna(0.0)
    
    # Save final daily sentiment
    final_csv_path = os.path.join(processed_dir, 'daily_sentiment.csv')
    final_df.to_csv(final_csv_path, index=False)
    logging.info(f"Saved daily sentiment to {os.path.normpath(final_csv_path)}")
    
    # Save to SQLite database
    try:
        import sys
        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from src.database import get_db
        from src.models import DailySentiment
        
        db = next(get_db())
        for _, row in final_df.iterrows():
            date_str = str(row['Date'])
            existing = db.query(DailySentiment).filter(DailySentiment.date == date_str).first()
            if existing:
                existing.sentiment = float(row['Sentiment'])
            else:
                db.add(DailySentiment(date=date_str, sentiment=float(row['Sentiment'])))
        db.commit()
        logging.info("Saved daily sentiment to SQLite database")
    except Exception as e:
        logging.error(f"Error saving daily sentiment to SQLite database: {e}")

    # 6. Plot Sentiment Timeline (Last 2 Years to avoid memory issues)
    plt.figure(figsize=(15, 5))
    
    # Filter for last 2 years for plotting if dataset is large
    plot_df = final_df.tail(730) if len(final_df) > 730 else final_df
    
    plt.plot(plot_df['Date'], plot_df['Sentiment'], color='purple', alpha=0.7, linewidth=1.2, label='FinBERT Daily Sentiment')
    
    # Fill positive green, negative red
    plt.fill_between(plot_df['Date'], plot_df['Sentiment'], 0, where=(plot_df['Sentiment'] > 0), color='green', alpha=0.3, interpolate=True)
    plt.fill_between(plot_df['Date'], plot_df['Sentiment'], 0, where=(plot_df['Sentiment'] < 0), color='red', alpha=0.3, interpolate=True)
    
    plt.axhline(0, color='black', linewidth=0.8, linestyle='--')
    plt.title('SENSEX Daily Sentiment Polarity (FinBERT)', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Aggregated Polarity (-1.0 to 1.0)')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    
    plot_path = os.path.join(plots_dir, 'sentiment_timeline.png')
    plt.savefig(plot_path, dpi=150) # Reduced DPI to avoid MemoryError
    logging.info(f"Saved plot to {os.path.normpath(plot_path)}")

if __name__ == "__main__":
    main()
