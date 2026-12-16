from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import datetime
import os

os.makedirs("database", exist_ok=True)
engine = create_engine("sqlite:///database/patients.db")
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

Base.metadata.create_all(engine)

SessionLocal = sessionmaker(bind=engine)
