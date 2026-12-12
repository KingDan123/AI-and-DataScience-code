import numpy as np, pandas as pd
rng = np.random.default_rng(42)
n = 150
branches = ["Bole", "Merkato", "Piassa", "Kazanchis"]
cats = {"Grains": (60, 120), "Oil": (150, 220), "Coffee": (200, 450), "Dairy": (40, 90)}
pay = ["Cash", "Telebirr", "Card"]
dates = pd.to_datetime("2026-09-01") + pd.to_timedelta(rng.integers(0, 90, n), unit="D")
cat = rng.choice(list(cats), n)
price = [round(rng.uniform(*cats[c]), 2) for c in cat]
df = pd.DataFrame({
    "date": dates.strftime("%Y-%m-%d"),
    "branch": rng.choice(branches, n),
    "category": cat,
    "quantity": rng.integers(1, 21, n).astype(float),
    "unit_price": price,
    "payment": rng.choice(pay, n),
}).sort_values("date").reset_index(drop=True)
df.to_csv("branch_sales_clean.csv", index=False)
raw = df.copy()
raw.loc[[7, 33, 58, 90, 112, 140], "quantity"] = np.nan
raw.loc[[12, 47, 99, 121, 133], "payment"] = np.nan
raw.loc[[20, 77], "quantity"] = 500
raw["unit_price"] = raw["unit_price"].astype(object)
for i in (5, 61, 118):
    raw.loc[i, "unit_price"] = f"{raw.loc[i,'unit_price']} Birr"
raw.loc[[3, 40, 88], "branch"] = [" bole", "MERKATO ", "piassa"]
raw = pd.concat([raw, raw.iloc[[10, 55, 100]]], ignore_index=True)
raw.to_csv("branch_sales_raw.csv", index=False)
print(raw.shape)
