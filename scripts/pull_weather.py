# Grabs daily rainfall and air temperature from NASA's POWER API for every lake.
# POWER can return the whole 2015-2026 history for one lat/lon in a single request, so we loop over unique coordinates (about 140) instead of all ~600 station rows.

import time
import pandas as pd
import requests

POWER = "https://power.larc.nasa.gov/api/temporal/daily/point"
IN_PATH = "data/nj_clean.csv"
OUT_PATH = "data/nj_weather.csv"

PAD_DAYS = 14            # pull a little extra history so the 14-day windows aren't empty
ROUND = 1               # around 11 km, roughly the POWER grid size, so no point going finer
SLEEP = 1.0
RETRY_WAITS = [5, 20, 60]


def fetch(lat, lon, start, end):
    params = {
        "parameters": "PRECTOTCORR,T2M,T2M_MAX",
        "community": "AG",
        "latitude": lat,
        "longitude": lon,
        "start": start,
        "end": end,
        "format": "JSON",
    }
    r = requests.get(POWER, params=params, timeout=120)
    r.raise_for_status()

    # POWER hands back {parameter: {"20150101": value, ...}}. Sort the day keys and reshape into a normal dataframe with one row per day.
    param = r.json()["properties"]["parameter"]
    days = sorted(param["PRECTOTCORR"].keys())
    out = pd.DataFrame({
        "date": [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in days],
        "precip_mm": [param["PRECTOTCORR"][d] for d in days],
        "airtemp_c": [param["T2M"][d] for d in days],
        "airtemp_max_c": [param["T2M_MAX"][d] for d in days],
    })
    return out.replace(-999.0, pd.NA)   # -999 is how POWER marks a missing value


def main():
    df = pd.read_csv(IN_PATH).dropna(subset=["lat", "lon", "date"])
    df["latr"] = df["lat"].round(ROUND)
    df["lonr"] = df["lon"].round(ROUND)
    coords = [tuple(x) for x in df.drop_duplicates(["latr", "lonr"])[["latr", "lonr"]].values]

    dates = pd.to_datetime(df["date"])
    start = (dates.min() - pd.Timedelta(days=PAD_DAYS)).strftime("%Y%m%d")
    end = dates.max().strftime("%Y%m%d")
    print(f"{len(coords)} unique coordinates, {start} to {end} (NASA POWER)")

    # If an earlier run saved partway, pick up where it left off instead of re-pulling.
    done = set()
    frames = []
    try:
        prev = pd.read_csv(OUT_PATH)
        if {"latr", "lonr"} <= set(prev.columns):
            frames.append(prev)
            done = set(zip(prev["latr"], prev["lonr"]))
            print(f"resuming: {len(done)} coordinates already saved")
    except FileNotFoundError:
        pass

    todo = [c for c in coords if c not in done]
    for i, (latr, lonr) in enumerate(todo, 1):
        got = False
        for attempt in range(len(RETRY_WAITS) + 1):
            try:
                w = fetch(latr, lonr, start, end)
                w.insert(0, "lonr", lonr)
                w.insert(0, "latr", latr)
                frames.append(w)
                got = True
                break
            except Exception as e:
                # POWER occasionally times out, so try again
                wait = RETRY_WAITS[min(attempt, len(RETRY_WAITS) - 1)]
                print(f"  {type(e).__name__} for ({latr},{lonr}): {e}; waiting {wait}s")
                time.sleep(wait)
        if not got:
            print(f"  gave up on ({latr},{lonr}) -- re-run to retry it")
            continue

        # save checkpoint every 10 coords so any crashes don't lose everything
        if i % 10 == 0:
            pd.concat(frames, ignore_index=True).to_csv(OUT_PATH, index=False)
            print(f"  {i}/{len(todo)} coordinates done")
        time.sleep(SLEEP)

    out = pd.concat(frames, ignore_index=True).drop_duplicates(["latr", "lonr", "date"])
    out.to_csv(OUT_PATH, index=False)
    n_coords = out[["latr", "lonr"]].drop_duplicates().shape[0]
    print(f"done: {len(out)} rows, {n_coords} coordinates -> {OUT_PATH}")


if __name__ == "__main__":
    main()
