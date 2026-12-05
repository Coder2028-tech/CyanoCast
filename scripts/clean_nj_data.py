# Turns raw Water Quality Portal dump into a clean table: one row per station per sample date, with chlorophyll, water temperature, and phosphorus
# Weather join, model, app all read from the file this script makes.

import pandas as pd

raw = pd.read_csv("data/nj_raw_wqp.csv", low_memory=False)
stations = pd.read_csv("data/nj_lake_stations.csv")

# keep only readings taken at the lake / reservoir monitoring stations
raw = raw[raw["MonitoringLocationIdentifier"].isin(stations["MonitoringLocationIdentifier"])]

# measured value arrives as text, so coerce it to a number and drop the blanks
raw["value"] = pd.to_numeric(raw["ResultMeasureValue"], errors="coerce")
raw = raw.dropna(subset=["value"])

pieces = []

# chlorophyll-a, everything converted to ug/L
# ug/L, ppb and mg/m3 are all the same number; mg/L is 1000x bigger, so scale up.
chl = raw[raw["CharacteristicName"] == "Chlorophyll a"].copy()
u = chl["ResultMeasure/MeasureUnitCode"].str.lower()
chl = chl[u.isin(["ug/l", "ppb", "mg/m3", "mg/l"])]
chl.loc[chl["ResultMeasure/MeasureUnitCode"].str.lower() == "mg/l", "value"] *= 1000
chl["measure"] = "chl_a"
pieces.append(chl[["MonitoringLocationIdentifier", "ActivityStartDate", "measure", "value"]])

# water temperature, everything converted to deg C
tmp = raw[raw["CharacteristicName"] == "Temperature, water"].copy()
tmp = tmp[tmp["ResultMeasure/MeasureUnitCode"].isin(["deg C", "deg F"])]
mask_f = tmp["ResultMeasure/MeasureUnitCode"] == "deg F"
tmp.loc[mask_f, "value"] = (tmp.loc[mask_f, "value"] - 32) * 5 / 9
tmp = tmp[(tmp["value"] >= 0) & (tmp["value"] <= 40)]   # drop bad readings
tmp["measure"] = "temp"
pieces.append(tmp[["MonitoringLocationIdentifier", "ActivityStartDate", "measure", "value"]])

# phosphorus, total phosphorus in mg/L only
phos = raw[raw["CharacteristicName"] == "Phosphorus"].copy()
phos = phos[phos["ResultSampleFractionText"] == "Total"]
phos = phos[phos["ResultMeasure/MeasureUnitCode"].isin(["mg/L", "mg/l as P"])]
phos["measure"] = "phosphorus"
pieces.append(phos[["MonitoringLocationIdentifier", "ActivityStartDate", "measure", "value"]])

long = pd.concat(pieces, ignore_index=True)

# pivot to one row per station-date; median collapses any duplicate same-day samples
wide = long.pivot_table(
    index=["MonitoringLocationIdentifier", "ActivityStartDate"],
    columns="measure",
    values="value",
    aggfunc="median",
).reset_index()
wide = wide.rename(columns={
    "MonitoringLocationIdentifier": "station",
    "ActivityStartDate": "date",
})

# attach each station's name and coordinates
st = stations.rename(columns={
    "MonitoringLocationIdentifier": "station",
    "MonitoringLocationName": "name",
    "LatitudeMeasure": "lat",
    "LongitudeMeasure": "lon",
})
wide = wide.merge(st[["station", "name", "lat", "lon"]], on="station", how="left")

wide = wide[["station", "name", "lat", "lon", "date", "chl_a", "temp", "phosphorus"]]
wide.to_csv("data/nj_clean.csv", index=False)

# check on how much of the data actually carries each measurement
has_chl = wide["chl_a"].notna()
has_temp = wide["temp"].notna()
has_phos = wide["phosphorus"].notna()
print(f"total station-dates:              {len(wide)}")
print(f"with chlorophyll:                 {has_chl.sum()}")
print(f"with chlorophyll + temperature:   {(has_chl & has_temp).sum()}")
print(f"with all three:                   {(has_chl & has_temp & has_phos).sum()}")
chl_counts = wide[has_chl].groupby("station").size()
print(f"stations with >= 5 chlorophyll dates: {(chl_counts >= 5).sum()} of {len(chl_counts)}")
