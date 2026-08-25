from sqlalchemy import create_engine

# MySQL database connection:
engine = create_engine("mysql+pymysql://root:@localhost/mydb")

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