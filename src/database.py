import os
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Ensure data directory exists
data_dir = os.path.join(base_dir, "data")
os.makedirs(data_dir, exist_ok=True)

db_path = os.path.join(data_dir, "algobot.db")

engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
