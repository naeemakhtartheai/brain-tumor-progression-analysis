from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool
import datetime
import os

os.makedirs("database", exist_ok=True)
# NullPool: open the file fresh for each session, so a replaced or deleted DB file is handled cleanly
engine = create_engine("sqlite:///database/patients.db", poolclass=NullPool)
Base = declarative_base()

class Patient(Base):
    __tablename__ = "patients"
    id = Column(Integer, primary_key=True)
    patient_id = Column(String, unique=True)
    name = Column(String)
    age = Column(Integer)
    gender = Column(String)

class Visit(Base):
    __tablename__ = "visits"
    id = Column(Integer, primary_key=True)
    patient_id = Column(String)
    visit_date = Column(DateTime, default=datetime.datetime.utcnow)
    tumor_volume = Column(Float)
    percent_change = Column(Float)
    status = Column(String)

def init_db():
    """Create the folder and tables if they don't exist (safe to call on every run)."""
    os.makedirs("database", exist_ok=True)
    Base.metadata.create_all(engine)


init_db()

SessionLocal = sessionmaker(bind=engine)
