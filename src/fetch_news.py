import os
import time
import requests
import feedparser
import pandas as pd
import urllib.parse
from datetime import datetime
from dotenv import load_dotenv
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

# Load environment variables
load_dotenv()
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
NEWSDATA_KEY = os.getenv("NEWSDATA_KEY")

class NewsFetcher:
    def __init__(self, tickers):
        self.tickers = tickers
        self.news_data = []
        # Strictly BSE 30 (SENSEX) Constituents and Index terms
        self.bse_strict_keywords = [
            'sensex', 'bse', 'nifty', 'dalal street', 'indian index',
            'reliance', 'tcs', 'hdfc bank', 'icici bank', 'infosys', 'sbi', 'bharti airtel',
            'itc', 'larsen', 'l&t', 'bajaj finance', 'kotak mahindra', 'axis bank',
            'hindustan unilever', 'hul', 'mahindra & mahindra', 'm&m', 'tata motors',
            'sun pharma', 'maruti suzuki', 'tata steel', 'titan', 'hcl tech',
            'power grid', 'ntpc', 'ultratech', 'indusind bank', 'nestle india',
            'tech mahindra', 'jsw steel', 'asian paints', 'wipro', 'adani ports',
            'tata consumer', 'bajaj finserv'
        ]

    def _is_relevant(self, text):
        """Strict relevance check for BSE/SENSEX related content"""
        if not text:
            return False
        text_lower = text.lower()
        return any(kw in text_lower for kw in self.bse_strict_keywords)

    def fetch_newsapi(self):
        """Fetch news from NewsAPI focusing strictly on SENSEX stocks"""
        if not NEWSAPI_KEY or NEWSAPI_KEY == "your_newsapi_key_here":
            logging.warning("NewsAPI key not found. Skipping NewsAPI fetch.")
            return

        logging.info("Fetching from NewsAPI (Strictly SENSEX)...")
        # Use a more targeted search query
        query = "OR ".join([f'"{kw}"' for kw in self.bse_strict_keywords[:10]]) # First 10 for search efficiency
        search_query_encoded = urllib.parse.quote(query)
        url = f"https://newsapi.org/v2/everything?q={search_query_encoded}&sortBy=publishedAt&language=en&apiKey={NEWSAPI_KEY}"
        
        try:
            response = requests.get(url)
            if response.status_code == 200:
                articles = response.json().get('articles', [])
                for article in articles:
                    title = article.get('title', '')
                    if self._is_relevant(title):
                        dt_str = article.get('publishedAt', '')
                        if dt_str:
                            dt = datetime.strptime(dt_str, "%Y-%m-%dT%H:%M:%SZ").strftime('%Y-%m-%d %H:%M:%S')
                        else:
                            dt = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                            
                        self.news_data.append({
                            "Date": dt,
                            "Ticker": "SENSEX",
                            "Headline": title,
                            "Source": f"NewsAPI ({article.get('source', {}).get('name', 'Unknown')})"
                        })
        except Exception as e:
            logging.error(f"NewsAPI fetch error: {e}")

    def fetch_moneycontrol_rss(self):
        """Fetch latest market news via Google News RSS with strict SENSEX filtering"""
        logging.info("Fetching from RSS (Moneycontrol/ET/BS) with strict SENSEX filter...")
        
        rss_urls = [
            "https://news.google.com/rss/search?q=site:moneycontrol.com+SENSEX+OR+BSE+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
            "https://news.google.com/rss/search?q=site:economictimes.indiatimes.com+SENSEX+OR+BSE+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
            "https://news.google.com/rss/search?q=site:business-standard.com+SENSEX+OR+BSE+when:1d&hl=en-IN&gl=IN&ceid=IN:en"
        ]
        
        try:
            for rss_url in rss_urls:
                source_domain = "Moneycontrol"
                if "economictimes" in rss_url:
                    source_domain = "Economic Times"
                elif "business-standard" in rss_url:
                    source_domain = "Business Standard"

                feed = feedparser.parse(rss_url)
                for entry in feed.entries:
                    if self._is_relevant(entry.title):
                        dt = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        if 'published_parsed' in entry and entry.published_parsed:
                            dt = time.strftime('%Y-%m-%d %H:%M:%S', entry.published_parsed)
                        
                        clean_headline = entry.title
                        if " - " in clean_headline:
                            clean_headline = " - ".join(clean_headline.split(" - ")[:-1])

                        self.news_data.append({
                            "Date": dt,
                            "Ticker": "SENSEX",
                            "Headline": clean_headline,
                            "Source": f"{source_domain} (RSS)"
                        })
        except Exception as e:
            logging.error(f"RSS fetch error: {e}")

    def fetch_newsdataio(self):
        """Fetch news from NewsData.io focusing strictly on BSE/SENSEX"""
        active_key = NEWSDATA_KEY
        if not active_key and NEWSAPI_KEY and NEWSAPI_KEY.startswith("pub_"):
            active_key = NEWSAPI_KEY
            
        if not active_key or active_key == "your_newsdata_key_here":
            logging.warning("NewsData API key not found. Skipping NewsData.io fetch.")
            return

        logging.info("Fetching from NewsData.io (Strictly BSE/SENSEX)...")
        
        # Searching for broad index terms
        queries = ["SENSEX", "BSE India", "Nifty 50"]
        for query in queries:
            query_enc = urllib.parse.quote(query)
            url = f"https://newsdata.io/api/1/news?apikey={active_key}&q={query_enc}&country=in&language=en"
            
            try:
                response = requests.get(url)
                if response.status_code == 200:
                    results = response.json().get('results', [])
                    for article in results:
                        title = article.get('title', '')
                        if self._is_relevant(title):
                            dt_str = article.get('pubDate', '')
                            dt = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                            if dt_str:
                                try:
                                    dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S").strftime('%Y-%m-%d %H:%M:%S')
                                except ValueError:
                                    try:
                                        dt = pd.to_datetime(dt_str).strftime('%Y-%m-%d %H:%M:%S')
                                    except:
                                        pass
                            
                            self.news_data.append({
                                "Date": dt,
                                "Ticker": "SENSEX",
                                "Headline": title,
                                "Source": f"NewsData.io ({article.get('source_id', 'Unknown')})"
                            })
                else:
                    logging.error(f"NewsData.io error: Status {response.status_code} - {response.text}")
            except Exception as e:
                logging.error(f"NewsData.io fetch error for {query}: {e}")

    def save_to_csv(self):
        if not self.news_data:
            logging.warning("No news data fetched. Check your API keys and internet connection.")
            return

        df = pd.DataFrame(self.news_data)
        
        # Sort by Date descending
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Filter out news older than 7 days to avoid archival news from RSS
        cutoff_date = datetime.now() - pd.Timedelta(days=7)
        df = df[df['Date'] >= cutoff_date]
        
        if df.empty:
            logging.warning("All fetched news was older than 7 days. Nothing saved.")
            return

        df.sort_values("Date", ascending=False, inplace=True)
        
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'raw')
        os.makedirs(output_dir, exist_ok=True)
        
        csv_path = os.path.join(output_dir, 'news_headlines.csv')
        df.to_csv(csv_path, index=False)
        logging.info(f"Successfully saved {len(df)} headlines to {os.path.normpath(csv_path)}")
        
        # Save to SQLite database
        try:
            import sys
            sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from src.database import get_db
            from src.models import NewsHeadline
            
            db = next(get_db())
            
            existing_headlines = { (row.date, row.headline) for row in db.query(NewsHeadline.date, NewsHeadline.headline).all() }
            
            new_records = []
            for _, row in df.iterrows():
                date_str = str(row['Date'])
                if (date_str, row['Headline']) not in existing_headlines:
                    new_records.append(NewsHeadline(
                        date=date_str,
                        ticker=row['Ticker'],
                        headline=row['Headline'],
                        source=row['Source']
                    ))
            
            if new_records:
                db.add_all(new_records)
                db.commit()
                logging.info(f"Successfully saved {len(new_records)} new headlines to SQLite database")
            else:
                logging.info("No new headlines to add to SQLite database")
        except Exception as e:
            logging.error(f"Error saving to SQLite database: {e}")

def main():
    # Target macro-economic and overall index news for the SENSEX
    tickers_to_watch = ["BSE SENSEX", "Indian Stock Market", "Nifty 50", "Indian Economy"]
    
    fetcher = NewsFetcher(tickers_to_watch)
    
    # 1. Fetch from sources
    fetcher.fetch_moneycontrol_rss()  # Runs even without keys
    fetcher.fetch_newsdataio()        # Requires NEWSDATA_KEY
    fetcher.fetch_newsapi()           # Requires NEWSAPI_KEY
    
    # 2. Save all to CSV immediately
    fetcher.save_to_csv()

if __name__ == "__main__":
    main()
