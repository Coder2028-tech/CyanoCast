# Pulls the raw water-quality data from the EPA Water Quality Portal.
# One request per characteristic (chlorophyll, water temp, phosphorus) for all of NJ since 2015, then stacked into one csv.

import io
import pandas as pd
import requests

BASE = "https://www.waterqualitydata.us/data/Result/search"
CHARS = ["Chlorophyll a", "Temperature, water", "Phosphorus"]
START = "01-01-2015"

def pull(characteristic):
    # US:34 is New Jersey; NWIS and STORET are the two data providers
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
    df["pulled_characteristic"] = c   # tag which pull each row came from
    frames.append(df)

out = pd.concat(frames, ignore_index=True)
out.to_csv("data/nj_raw_wqp.csv", index=False)
print(f"\nsaved data/nj_raw_wqp.csv with {len(out)} total rows")
