# Forecast dashboard data

The dashboard uses the existing React/shadcn app in `npm/apps/web`.
This folder contains the Cartopy map generator that turns the pipeline's
`data/forecasts/<region>/forecast_<region>_<date>.nc` outputs into maps and a
manifest served by that app.

Install the root Python requirements, then generate the maps:

```powershell
.\.venv\Scripts\python.exe dashboard\generate_plots.py
```

By default, the latest available forecast is selected independently for each
region. To select a specific initialization date, pass `--date YYYY-MM-DD`.
The generated maps and manifest are written to the web app's `public\forecasts`
folder. Run the web app from `npm\apps\web` with `npm run dev`.

The first Cartopy run may download Natural Earth coastline data. The plots use
the forecast's log10 concentration values converted to mg m-3 and one shared
logarithmic color scale across all regions, leads, and quantiles.
