# preprocess.py
import pandas as pd
from pathlib import Path

IN = Path("online_retail.csv")   # đặt file ở cùng thư mục hoặc sửa đường dẫn
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(IN, encoding='latin1')
# Basic cleaning
df = df.dropna(subset=["InvoiceNo", "Description"])
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]  # remove returns
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
# Optional: drop rows missing CustomerID if required
df = df.dropna(subset=["CustomerID"])
# Normalize Description
df["Description"] = df["Description"].str.strip()

# Save processed
df.to_csv(OUT_DIR / "processed.csv", index=False)

# Build transactions: one invoice -> list of descriptions
transactions = df.groupby("InvoiceNo")["Description"].apply(list).reset_index()
transactions.to_csv(OUT_DIR / "transactions.csv", index=False)

print("Done. saved processed.csv and transactions.csv in outputs/")
