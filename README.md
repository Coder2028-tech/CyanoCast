# CyanoCast

CyanoCast is an experimental New Jersey cyanobacteria-risk dashboard. The frontend turns the model export in `data/frontend/lakes.json` into a searchable, filterable lake map with station-level risk details.

## Run locally

Requires Node.js 20 or newer.

```bash
npm install
npm run dev
```

Open the local URL printed by Vite. Create a production build with `npm run build`; the output is written to `dist/`.

## Data flow

The Python pipeline exports `data/frontend/lakes.json`. Vite exposes that directory as the app's public directory, so a pipeline refresh automatically updates the map without copying generated data into the source tree.

The risk forecast is experimental and is not an official health advisory. Users should confirm conditions through the New Jersey Department of Environmental Protection before entering the water.
