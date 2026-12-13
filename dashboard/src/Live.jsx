import { useEffect, useMemo, useRef, useState } from "react";
import { CircleMarker, MapContainer, Polyline, TileLayer, Tooltip } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import { canExplain, clock, explain, getHospitals, getReplay, SCENARIOS, STRATEGIES } from "./data.js";

const SHORT = { pims: "PIMS", polyclinic: "Polyclinic", cda: "Capital (CDA)", shifa: "Shifa", qih: "Quaid-e-Azam" };
const status = (share) =>
  share >= 1 ? { key: "over", label: "Over capacity", icon: "▲", color: "#dc3c3d" }
  : share >= 0.85 ? { key: "busy", label: "Busy", icon: "●", color: "#fbb315" }
  : { key: "ok", label: "Has room", icon: "✓", color: "#0aac23" };

function Choice({ legend, options, value, onChange }) {
  return (
    <fieldset className="choice">
      <legend>{legend}</legend>
      {Object.entries(options).map(([k, o]) => (
        <label key={k} className={k === value ? "on" : ""}>
          <input type="radio" name={legend} checked={k === value} onChange={() => onChange(k)} />
          <strong>{legend === "Strategy" ? `${k}. ` : ""}{o.name}</strong><span>{o.text}</span>
        </label>
      ))}
    </fieldset>
  );
}

function Load({ h, now, predicted, high, waiting, icu, reserved }) {
  const max = Math.max(1.5, high / h.beds);
  const pct = (v) => `${Math.min(100, (v / h.beds / max) * 100)}%`;
  const s = status(Math.max(now + waiting, predicted) / h.beds);
  return (
    <li className="load">
      <div className="row"><strong>{SHORT[h.id]}</strong><span className={`tag ${s.key}`}>{s.icon} {s.label}</span></div>
      <div className="bar" role="img" aria-label={`${now} of ${h.beds} beds in use, ${predicted} patients predicted in 6 hours`}>
        <i className="band" style={{ left: pct(predicted), width: `calc(${pct(high)} - ${pct(predicted)})` }} />
        <i className="fill" style={{ width: pct(now) }} />
        <i className="mark" style={{ left: pct(predicted) }} />
        <i className="cap" style={{ left: pct(h.beds) }} />
      </div>
      <p>{now} of {h.beds} beds in use · {predicted.toFixed(0)} predicted · {waiting} waiting · ICU {icu}/{h.icu}{reserved ? ` · ${reserved} held` : ""}</p>
    </li>
  );
}

export default function Live() {
  const [scenario, setScenario] = useState("normal");
  const [strategy, setStrategy] = useState("C");
  const [seed, setSeed] = useState(0);
  const [hospitals, setHospitals] = useState([]);
  const [run, setRun] = useState(null);
  const [error, setError] = useState("");
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [filter, setFilter] = useState("actions");
  const [plain, setPlain] = useState({});
  const cache = useRef({});

  useEffect(() => { getHospitals().then(setHospitals).catch((e) => setError(e.message)); }, []);
  useEffect(() => {
    let live = true;
    const key = `${scenario}_${strategy}_${seed}`;
    setError(""); setPlain({});
    (cache.current[key] ??= getReplay(scenario, strategy, seed))
      .then((r) => live && setRun(r))
      .catch((e) => { delete cache.current[key]; if (live) { setRun(null); setError(e.message); } });
    return () => { live = false; };
  }, [scenario, strategy, seed]);
  const last = run ? run.samples.length - 1 : 0;
  useEffect(() => {
    if (!playing) return undefined;
    const id = setInterval(() => setStep((s) => Math.min(s + 1, last)), 450);
    return () => clearInterval(id);
  }, [playing, last]);
  useEffect(() => { if (playing && step >= last) setPlaying(false); }, [playing, step, last]);

  const s = run?.samples[Math.min(step, last)];
  const minute = s?.minute ?? 0;
  const byId = useMemo(() => Object.fromEntries(hospitals.map((h) => [h.id, h])), [hospitals]);
  const past = useMemo(() => (run ? run.decisions.map((d, i) => ({ ...d, i })).filter((d) => d.minute <= minute) : []), [run, minute]);
  const listed = past.filter((d) => filter === "all" || d.kind !== "route").slice(-30).reverse();
  const recent = past.filter((d) => d.minute > minute - 30 && d.kind !== "reserve");
  const overflow = run ? run.overflow.filter((o) => o.minute <= minute).length : 0;
  const start = () => { if (step >= last) setStep(0); setPlaying(!playing); };
  const ask = (i) => explain(scenario, strategy, seed, i)
    .then((r) => setPlain((p) => ({ ...p, [i]: r.text })))
    .catch(() => setPlain((p) => ({ ...p, [i]: "The explanation service is not available right now." })));
  const line = (d) => {
    const to = byId[d.target], from = d.kind === "route" ? run.zones[d.zone] : byId[d.source] && [byId[d.source].lat, byId[d.source].lon];
    return to && from ? [from, [to.lat, to.lon]] : null;
  };

  return (
    <div className="live">
      <h1>Run a scenario</h1>
      <p className="lead">Three simulated days in Islamabad. Pick a scenario and a strategy, then press play.</p>
      <div className="controls">
        <Choice legend="Scenario" options={SCENARIOS} value={scenario} onChange={(v) => { setScenario(v); setStep(0); }} />
        <Choice legend="Strategy" options={STRATEGIES} value={strategy} onChange={setStrategy} />
      </div>
      {error && <p className="error" role="alert">{error}. Please reload the page.</p>}
      {s && hospitals.length > 0 && (
        <>
          <div className="player">
            <button type="button" onClick={start}>{playing ? "Pause" : step >= last ? "Play again" : "Play"}</button>
            <input type="range" min="0" max={last} value={Math.min(step, last)} aria-label="Time" aria-valuetext={clock(minute)}
              onChange={(e) => { setPlaying(false); setStep(+e.target.value); }} />
            <output>{clock(minute)}</output>
            <label>Random run <select value={seed} onChange={(e) => setSeed(+e.target.value)}>{[0, 1, 2].map((n) => <option key={n} value={n}>{n + 1}</option>)}</select></label>
          </div>
          <div className="grid">
            <section className="map" aria-label="Map of hospitals">
              <MapContainer bounds={hospitals.map((h) => [h.lat, h.lon])} boundsOptions={{ padding: [60, 40] }} scrollWheelZoom={false}>
                <TileLayer url="https://tile.openstreetmap.org/{z}/{x}/{y}.png" attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' />
                {recent.map((d) => { const l = line(d); return l && <Polyline key={d.i} positions={l} pathOptions={{ color: d.kind === "route" ? "#191919" : "#6a4ce2", weight: 2.5, dashArray: d.kind === "route" ? null : "6 6" }} />; })}
                {run.incident && minute >= run.incident.minute && (
                  <CircleMarker center={run.zones[run.incident.zone]} radius={9} pathOptions={{ color: "#fff", weight: 2, fillColor: "#191919", fillOpacity: 1 }}><Tooltip permanent direction="bottom">Incident</Tooltip></CircleMarker>
                )}
                {hospitals.map((h, i) => {
                  const st = status(Math.max(s.beds[i] + s.queue[i], s.predicted[i]) / h.beds);
                  return (
                    <CircleMarker key={h.id} center={[h.lat, h.lon]} radius={9 + Math.sqrt(h.beds)} pathOptions={{ color: "#fff", weight: 2, fillColor: st.color, fillOpacity: 0.95 }}>
                      <Tooltip permanent direction={{ pims: "left", cda: "top", polyclinic: "right", shifa: "right", qih: "bottom" }[h.id]}>{st.icon} {SHORT[h.id]} {s.beds[i]}/{h.beds}</Tooltip>
                    </CircleMarker>
                  );
                })}
              </MapContainer>
              <p className="key">Circle colour: the higher of the current load (in beds and waiting) and the load predicted in 6 hours. Solid line: ambulance. Dashed line: transfer. Both from the last 30 minutes, drawn straight.</p>
            </section>
            <section>
              <h2>Current and predicted load</h2>
              <ul className="loads">
                {hospitals.map((h, i) => <Load key={h.id} h={h} now={s.beds[i]} predicted={s.predicted[i]} high={s.predicted_high[i]} waiting={s.queue[i]} icu={s.icu[i]} reserved={s.reserved[i]} />)}
              </ul>
              <p className="key">Filled bar: beds in use. Black line: predicted patients in 6 hours, shaded up to a cautious estimate. Grey line: bed capacity. Idle ambulances: {s.idle_ambulances}.</p>
            </section>
          </div>
          <section className="log">
            <div className="row">
              <h2>Alerts and decisions</h2>
              <label>Show <select value={filter} onChange={(e) => setFilter(e.target.value)}><option value="actions">Alerts and transfers</option><option value="all">Everything</option></select></label>
            </div>
            <p>{overflow} overflow events and {past.filter((d) => d.kind === "transfer").length} transfers requested so far.</p>
            {listed.length === 0 && <p className="empty">Nothing yet. Press play, or show everything to see ambulance routing.</p>}
            <ol>
              {listed.map((d) => (
                <li key={d.i}>
                  <time>{clock(d.minute)}</time><b>{d.agent.startsWith("hospital") ? "Hospital agent" : d.agent === "rescue rule" ? "Standard rule" : d.agent === "routing" ? "Routing" : "Coordinator"}</b>
                  <span>{plain[d.i] ?? d.text}{canExplain && !plain[d.i] && <button type="button" className="link" onClick={() => ask(d.i)}>Explain simply</button>}</span>
                </li>
              ))}
            </ol>
          </section>
          <section>
            <h2>This run in numbers</h2>
            <dl className="tiles">
              {[["Average wait for a bed", run.metrics.wait_mean, "min"], ["Most urgent patients", run.metrics.wait_urgent, "min"], ["Transfers", run.metrics.transfers, ""], ["Overflow events", run.metrics.overflow_events, ""], ["Ambulance time", run.metrics.ambulance_minutes, "min"]].map(([k, v, u]) => (
                <div key={k}><dt>{k}</dt><dd>{v.toFixed(u ? 1 : 0)} <small>{u}</small></dd></div>
              ))}
            </dl>
            <p className="key">One random run over all three days. Single runs vary a lot: see <a href="#/results">Results</a> for averages over 30 runs.</p>
          </section>
        </>
      )}
    </div>
  );
}
