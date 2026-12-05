import { useEffect, useMemo, useState } from "react";
import { CircleMarker, MapContainer, Popup, TileLayer, useMap } from "react-leaflet";

const TIERS = {
  Safe: { color: "#36d99a", index: 0, copy: "Low modeled bloom risk" },
  Watch: { color: "#f3cf62", index: 1, copy: "Conditions deserve attention" },
  Warning: { color: "#ff9854", index: 2, copy: "Elevated bloom likelihood" },
  Danger: { color: "#ff5d63", index: 3, copy: "Avoid visible surface blooms" },
};

function Logo() {
  return <span className="logo-mark" aria-hidden="true"><i /><i /><i /></span>;
}

function FlyToLake({ lake }) {
  const map = useMap();
  useEffect(() => {
    if (lake) map.flyTo([lake.lat, lake.lon], 13, { duration: 1.1 });
  }, [lake, map]);
  return null;
}

function RiskPill({ level }) {
  return <span className={`risk-pill risk-${level.toLowerCase()}`}><i />{level}</span>;
}

function App() {
  const [payload, setPayload] = useState(null);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState(null);
  const [filter, setFilter] = useState("All");
  const [panelOpen, setPanelOpen] = useState(false);

  useEffect(() => {
    fetch("/lakes.json")
      .then((response) => {
        if (!response.ok) throw new Error("Forecast file could not be loaded");
        return response.json();
      })
      .then((data) => {
        setPayload(data);
        setSelected(data.lakes?.[0] ?? null);
      })
      .catch(() => setError("The lake forecast dataset is temporarily unavailable."));
  }, []);

  const lakes = payload?.lakes ?? [];
  const visibleLakes = useMemo(() => {
    const normalized = query.trim().toLowerCase();
    return lakes.filter((lake) => {
      const matchesTier = filter === "All" || lake.risk_name === filter;
      const matchesSearch = !normalized || lake.name.toLowerCase().includes(normalized) || lake.station.toLowerCase().includes(normalized);
      return matchesTier && matchesSearch;
    });
  }, [lakes, query, filter]);

  const counts = useMemo(() => lakes.reduce((acc, lake) => {
    acc[lake.risk_name] = (acc[lake.risk_name] || 0) + 1;
    return acc;
  }, {}), [lakes]);

  const highRisk = (counts.Warning || 0) + (counts.Danger || 0);
  const monitored = new Set(lakes.map((lake) => `${lake.lat},${lake.lon}`)).size;

  function chooseLake(lake) {
    setSelected(lake);
    setPanelOpen(true);
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="CyanoCast home"><Logo /><span>CYANO<em>CAST</em></span></a>
        <nav aria-label="Primary navigation">
          <a className="active" href="#map">Risk map</a>
          <a href="#method">How it works</a>
          <a href="#about">About</a>
        </nav>
        <a className="source-link" href="https://dep.nj.gov/hab/" target="_blank" rel="noreferrer">NJ official advisories <span>↗</span></a>
      </header>

      <main id="top">
        <section className="hero">
          <div className="eyebrow">New Jersey lake conditions</div>
          <h1>A clearer look<br />at the water.</h1>
          <p className="hero-copy">A simple view of cyanobacteria risk across New Jersey, based on recent lake samples and weather.</p>
          <a className="cta" href="#map">View the lake map <span>↓</span></a>
        </section>

        <section className="stats" aria-label="Dataset overview">
          <div><strong>{payload ? monitored : "—"}</strong><span>Monitoring locations</span></div>
          <div><strong>{payload ? highRisk : "—"}</strong><span>Elevated-risk readings</span></div>
          <div><strong>{payload?.generated ? new Date(`${payload.generated}T12:00:00`).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" }) : "Loading"}</strong><span>Model snapshot</span></div>
          <div className="experimental"><span>For awareness only</span><small>Check official advisories before visiting</small></div>
        </section>

        <section className="map-section" id="map">
          <div className="section-heading">
            <div><span className="kicker">Lake map</span><h2>Find current risk estimates</h2></div>
            <p>Search for a monitoring station or choose a point on the map to see the latest available estimate.</p>
          </div>

          <div className="map-card">
            <div className="map-tools">
              <label className="search"><span>⌕</span><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search lake or station" /></label>
              <div className="filters" aria-label="Filter by risk level">
                {["All", ...Object.keys(TIERS)].map((tier) => <button key={tier} className={filter === tier ? "selected" : ""} onClick={() => setFilter(tier)}>{tier}{tier !== "All" && <i style={{ background: TIERS[tier].color }} />}</button>)}
              </div>
              <span className="result-count">{visibleLakes.length} results</span>
            </div>

            <div className="map-wrap">
              {error ? <div className="state-message">{error}</div> : !payload ? <div className="state-message">Loading forecast data…</div> : (
                <MapContainer center={[40.25, -74.55]} zoom={8} scrollWheelZoom className="lake-map">
                  <TileLayer attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
                  <FlyToLake lake={selected} />
                  {visibleLakes.map((lake) => <CircleMarker key={lake.station} center={[lake.lat, lake.lon]} radius={selected?.station === lake.station ? 10 : 6} pathOptions={{ color: "#071813", weight: 2, fillColor: TIERS[lake.risk_name]?.color, fillOpacity: .95 }} eventHandlers={{ click: () => chooseLake(lake) }}><Popup><strong>{lake.name}</strong><br />{lake.station}<br /><RiskPill level={lake.risk_name} /></Popup></CircleMarker>)}
                </MapContainer>
              )}

              <aside className={`detail-panel ${panelOpen ? "open" : ""}`}>
                {selected && <>
                  <button className="panel-close" onClick={() => setPanelOpen(false)} aria-label="Close details">×</button>
                  <span className="panel-label">Selected station</span>
                  <h3>{selected.name}</h3>
                  <p className="station-id">{selected.station}</p>
                  <RiskPill level={selected.risk_name} />
                  <div className="score"><div><strong>{selected.risk_score}</strong><span>/ 100</span></div><small>Risk estimate</small></div>
                  <div className="meter"><i style={{ width: `${selected.risk_score}%`, background: TIERS[selected.risk_name]?.color }} /></div>
                  <p className="risk-copy">{TIERS[selected.risk_name]?.copy}. This estimate is based on the latest available measurement and recent weather.</p>
                  <dl>
                    <div><dt>Latest chlorophyll-a</dt><dd>{selected.latest_chl_a?.toFixed(1)} <small>µg/L</small></dd></div>
                    <div><dt>Danger probability</dt><dd>{selected.danger_prob}%</dd></div>
                    <div><dt>7-day rainfall</dt><dd>{selected.drivers.precip_7d_mm?.toFixed(1)} <small>mm</small></dd></div>
                    <div><dt>7-day avg. air temp</dt><dd>{selected.drivers.airtemp_7d_mean_c?.toFixed(1)} <small>°C</small></dd></div>
                  </dl>
                  <p className="reading-date">Latest reading · {new Date(`${selected.latest_reading_date}T12:00:00`).toLocaleDateString()}</p>
                </>}
              </aside>
            </div>
            <div className="legend">{Object.entries(TIERS).map(([name, tier]) => <span key={name}><i style={{ background: tier.color }} />{name}</span>)}<p>Click a marker for details</p></div>
          </div>
        </section>

        <section className="method" id="method">
          <div className="section-heading"><div><span className="kicker">How it works</span><h2>Built from observations, not guesses</h2></div><p>CyanoCast combines lake samples and recent weather into four easy-to-read risk levels. It complements—not replaces—official testing.</p></div>
          <div className="method-grid">
            <article><b>01</b><h3>Lake samples</h3><p>Chlorophyll-a, water temperature, phosphorus, and sampling history describe the lake's recent condition.</p></article>
            <article><b>02</b><h3>Recent weather</h3><p>Rainfall and air temperature provide context for the conditions that can encourage blooms.</p></article>
            <article><b>03</b><h3>A readable estimate</h3><p>The model brings those signals together and places each station into one of four risk levels.</p></article>
          </div>
        </section>

        <section className="notice" id="about"><div><Logo /><span>Before you go</span></div><p>Lake conditions can change quickly. Stay out of water with visible scum, mats, discoloration, or an unusual odor, and confirm current conditions with the New Jersey Department of Environmental Protection.</p><a href="https://dep.nj.gov/hab/" target="_blank" rel="noreferrer">Official NJ resources ↗</a></section>
      </main>

      <footer><a className="brand" href="#top"><Logo /><span>CYANO<em>CAST</em></span></a><p>Experimental cyanobacteria risk intelligence for New Jersey.</p><span>Data snapshot · {payload?.generated || "—"}</span></footer>
    </div>
  );
}

export default App;
