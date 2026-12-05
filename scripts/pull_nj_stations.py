# Pulls list of NJ lake/reservoir monitoring stations and their coordinates.
# Also prints a quick breakdown of the raw pull so we know what units and fractions we're dealing with before cleaning.

import io
import pandas as pd
import requests

URL = "https://www.waterqualitydata.us/data/Station/search"
params = {
    "statecode": "US:34",
    "siteType": "Lake, Reservoir, Impoundment",   # lakes only, no rivers or streams
    "mimeType": "csv",
    "providers": ["NWIS", "STORET"],
}
r = requests.get(URL, params=params, timeout=180)
r.raise_for_status()
st = pd.read_csv(io.StringIO(r.text), low_memory=False)

# keep just the id, name, and coordinates, one row per station
st = st[["MonitoringLocationIdentifier", "MonitoringLocationName",
         "LatitudeMeasure", "LongitudeMeasure"]].drop_duplicates("MonitoringLocationIdentifier")
st.to_csv("data/nj_lake_stations.csv", index=False)
print(f"lake stations: {len(st)}")

# how much of the raw pull actually sits at a lake station
raw = pd.read_csv("data/nj_raw_wqp.csv", low_memory=False)
lake = raw[raw["MonitoringLocationIdentifier"].isin(st["MonitoringLocationIdentifier"])]
print(f"raw rows: {len(raw)}  |  rows at lake stations: {len(lake)}")
print(f"date range: {lake['ActivityStartDate'].min()} to {lake['ActivityStartDate'].max()}")

# what units each characteristic comes in, so cleaning knows what to convert
print("\nrows by characteristic and unit:")
print(lake.groupby(["CharacteristicName", "ResultMeasure/MeasureUnitCode"], dropna=False).size().to_string())

print("\nphosphorus by sample fraction:")
p = lake[lake["CharacteristicName"] == "Phosphorus"]
print(p.groupby("ResultSampleFractionText", dropna=False).size().to_string())
