from sqlalchemy import create_engine
import os
from dotenv import load_dotenv
load_dotenv()  # reads .env into environment

user = os.getenv("DB_USER")
pw   = os.getenv("DB_PASSWORD")
host = os.getenv("DB_HOST")
port = os.getenv("DB_PORT")
name = os.getenv("DB_NAME")

# MySQL database connection:
engine = create_engine(f"mysql+pymysql://{user}:@{host}/{name}")

with engine.connect() as conn:
    print("Connected successfully!")

import pandas as pd

query = """
    SELECT *
    FROM loan_data
    WHERE loan_amount_requested > 25000;
"""
df = pd.read_sql(query, con=engine)
print(df.head())