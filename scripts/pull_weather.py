"""
pull_weather.py
Pull daily weather (rainfall + air temperature) for every lake coordinate in
data/nj_clean.csv, from NASA's POWER daily API. POWER is designed for bulk
multi-year point pulls and does not rate-limit heavy historical requests the way
the free Open-Meteo tier does.

This is the one step that needs internet. Run it from the repo root:
    python scripts/pull_weather.py

Output: data/nj_weather.csv  (latr, lonr, date, precip_mm, airtemp_c, airtemp_max_c)
Safe to re-run: it resumes and skips coordinates already saved.

Variables (NASA POWER, units already metric):
    PRECTOTCORR  bias-corrected precipitation  (mm/day)
    T2M          mean 2 m air temperature       (deg C)
    T2M_MAX      max  2 m air temperature        (deg C)
"""
import time
import pandas as pd
import requests

POWER = "https://power.larc.nasa.gov/api/temporal/daily/point"
IN_PATH = "data/nj_clean.csv"
OUT_PATH = "data/nj_weather.csv"
PAD_DAYS = 14
ROUND = 1
SLEEP = 1.0
RETRY_WAITS = [5, 20, 60]


def fetch(lat, lon, start, end):
    params = {
        "parameters": "PRECTOTCORR,T2M,T2M_MAX",
        "community": "AG",
        "latitude": lat, "longitude": lon,
        "start": start, "end": end,
        "format": "JSON",
    }
    r = requests.get(POWER, params=params, timeout=120)
    r.raise_for_status()
    p = r.json()["properties"]["parameter"]
    days = sorted(p["PRECTOTCORR"].keys())
    df = pd.DataFrame({
        "date": [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in days],
        "precip_mm": [p["PRECTOTCORR"][d] for d in days],
        "airtemp_c": [p["T2M"][d] for d in days],
        "airtemp_max_c": [p["T2M_MAX"][d] for d in days],
    })
    return df.replace(-999.0, pd.NA)


def main():
    df = pd.read_csv(IN_PATH).dropna(subset=["lat", "lon", "date"])
    df["latr"] = df["lat"].round(ROUND)
    df["lonr"] = df["lon"].round(ROUND)
    coords = [tuple(x) for x in
              df.drop_duplicates(["latr", "lonr"])[["latr", "lonr"]].values]

    dates = pd.to_datetime(df["date"])
    start = (dates.min() - pd.Timedelta(days=PAD_DAYS)).strftime("%Y%m%d")
    end = dates.max().strftime("%Y%m%d")
    print(f"{len(coords)} unique coordinates, {start} to {end} (NASA POWER)")

    done, frames = set(), []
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
        for attempt in range(len(RETRY_WAITS) + 1):
            try:
                w = fetch(latr, lonr, start, end)
                w.insert(0, "lonr", lonr)
                w.insert(0, "latr", latr)
                frames.append(w)
                break
            except Exception as e:
                wait = RETRY_WAITS[min(attempt, len(RETRY_WAITS) - 1)]
                print(f"  {type(e).__name__} for ({latr},{lonr}): {e}; waiting {wait}s")
                time.sleep(wait)
        else:
            print(f"  GAVE UP on ({latr},{lonr}) (re-run to retry it)")
            continue
        if i % 10 == 0:
            pd.concat(frames, ignore_index=True).to_csv(OUT_PATH, index=False)
            print(f"  {i}/{len(todo)} coordinates done")
        time.sleep(SLEEP)

    out = pd.concat(frames, ignore_index=True).drop_duplicates(["latr", "lonr", "date"])
    out.to_csv(OUT_PATH, index=False)
    print(f"done: {len(out)} rows, "
          f"{out[['latr','lonr']].drop_duplicates().shape[0]} coordinates -> {OUT_PATH}")


if __name__ == "__main__":
    main()
