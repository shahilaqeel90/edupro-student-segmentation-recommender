"""Quick look at every sheet of the source workbook (shape, columns, first rows).

Run:  python src/check_data.py
"""
import pandas as pd

from config import RAW_FILE

excel = pd.ExcelFile(RAW_FILE)
print("Available sheets:", excel.sheet_names)

for sheet in excel.sheet_names:
    df = excel.parse(sheet)
    print(f"\nSheet: {sheet} | shape {df.shape}")
    print("Columns:", df.columns.tolist())
    print(df.head())
