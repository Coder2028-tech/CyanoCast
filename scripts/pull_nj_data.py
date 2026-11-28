import io
import pandas as pd
import requests

BASE = "https://www.waterqualitydata.us/data/Result/search"
CHARS = ["Chlorophyll a", "Temperature, water", "Phosphorus"]
START = "01-01-2015"

def pull(characteristic):
    params = {
        "statecode": "US:34",
        "characteristicName": characteristic,
        "startDateLo": START,
        "mimeType": "csv",
        "dataProfile": "resultPhysChem",
        "providers": ["NWIS", "STORET"],
    }
    print(f"pulling {characteristic} ...")
    r = requests.get(BASE, params=params, timeout=180)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), low_memory=False)
    print(f"  {len(df)} rows")
    return df

frames = []
for c in CHARS:
    df = pull(c)
    df["pulled_characteristic"] = c
    frames.append(df)

out = pd.concat(frames, ignore_index=True)
out.to_csv("data/nj_raw_wqp.csv", index=False)
print(f"\nsaved data/nj_raw_wqp.csv with {len(out)} total rows")