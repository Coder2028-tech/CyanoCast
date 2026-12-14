# CyanoCast

CyanoCast forecasts harmful-algal-bloom risk for every monitored New Jersey lake. It joins EPA Water Quality Portal readings with NASA POWER daily weather and runs a Random Forest classifier tuned for catching dangerous blooms. The pipeline refreshes itself weekly through GitHub Actions. Built by Riya Laheja and Madhubala Mohanakrishnan, Ridge High School (Basking Ridge, NJ).

**Live site:** [add URL]
**Technical report:** `docs/CyanoCast_Report.pdf`
**Video:** [add YouTube link after filming]

## How it works

- **Data sources:** EPA Water Quality Portal (chlorophyll-a, water temperature, phosphorus for ~600 NJ monitoring stations) and NASA POWER (daily rainfall and air temperature per lake coordinate).
- **Model:** Random Forest classifier trained on 11 years of public data and validated with leave-one-lake-out cross-validation across 95 NJ lakes.
- **Results on the Danger tier (chl-a at or above 40 µg/L):** 84% recall at 0.66 precision, versus 59% recall for a naive persistence baseline at comparable precision.
- **Pipeline:** Weekly GitHub Actions job re-pulls data, re-scores every lake, and commits the update. The model stays frozen at the validated version; only the data moves.

## Run locally

Requires Node.js 20 or newer.

```bash
npm install
npm run dev
```

Open the local URL printed by Vite. Create a production build with `npm run build`; the output is written to `dist/`.

## Data flow

The Python pipeline exports `data/frontend/lakes.json`. Vite exposes that directory as the app's public directory, so a pipeline refresh automatically updates the map without copying generated data into the source tree.

## Repository layout

- `scripts/` — data pulls, training, and the LR-vs-RF comparison script
- `data/` — raw and processed data, plus the frontend export
- `src/` — React frontend
- `.github/workflows/` — the weekly refresh job
- `docs/` — technical report, pipeline diagram, validation figures

## Safety disclaimer

The risk forecast is experimental and is not an official health advisory. Users should confirm conditions through the New Jersey Department of Environmental Protection ([dep.nj.gov/hab](https://dep.nj.gov/hab)) before entering the water.

## Acknowledgements

We used Claude for debugging support, and feedback on written drafts. All project decisions, architecture, final code, and the final written submission were produced by us.

## License

MIT
