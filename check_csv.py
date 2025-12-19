import pandas as pd
import config
import os

csv_path = config.MOVIES_CSV_PATH
print(f"Checking CSV at: {csv_path}")

try:
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"CSV Row Count: {len(df)}")
    else:
        print("CSV file not found.")
except Exception as e:
    print(f"Error reading CSV: {e}")
