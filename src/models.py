from sqlalchemy import Column, Integer, String, Float
from src.database import Base

class MarketData(Base):
    __tablename__ = "market_data"
    id = Column(Integer, primary_key=True, index=True)
    date = Column(String, index=True, unique=True)
    open = Column(Float)
    high = Column(Float)
    low = Column(Float)
    close = Column(Float)
    volume = Column(Float)

class NewsHeadline(Base):
    __tablename__ = "news_headlines"
    id = Column(Integer, primary_key=True, index=True)
    date = Column(String, index=True)
    ticker = Column(String)
    headline = Column(String)
    source = Column(String)
    sentiment = Column(Float, nullable=True)

class DailySentiment(Base):
    __tablename__ = "daily_sentiment"
    id = Column(Integer, primary_key=True, index=True)
    date = Column(String, index=True, unique=True)
    sentiment = Column(Float)
