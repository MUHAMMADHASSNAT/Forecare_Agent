import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, LabelList, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { getResults, SCENARIOS, STRATEGIES } from "./data.js";

const HORIZONS = { "all 72h": "All 72 hours", "1-24h": "First day", "25-48h": "Second day", "49-72h": "Third day" };
const METRICS = {
  wait_mean: ["Average wait for a bed", "minutes"], wait_urgent: ["Wait of the most urgent patients", "minutes"],
  transfers: ["Transfers between hospitals", "per 3 days"], overflow_events: ["Overflow events", "per 3 days"],
  occupancy_imbalance: ["Uneven load between hospitals", "percentage points"], ambulance_minutes: ["Ambulance time, dispatch to hospital", "minutes"],
};
const axis = { fontSize: 12, fill: "#5c6470" };
const n = (v, d = 1) => (v == null ? "–" : (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d));

export default function Results() {
  const [r, setR] = useState(null);
  const [error, setError] = useState("");
  const [data, setData] = useState("isfahan");
  const [horizon, setHorizon] = useState("all 72h");
  const [scenario, setScenario] = useState("peak");
  useEffect(() => { getResults().then(setR).catch((e) => setError(e.message)); }, []);
  if (error) return <p className="error" role="alert">{error}. Please reload the page.</p>;
  if (!r) return <p>Loading…</p>;

  const models = r.forecast.filter((x) => x.dataset === data && x.horizon === horizon).sort((a, b) => a.daily_MAE - b.daily_MAE);
  const chart = (m) => Object.entries(SCENARIOS).map(([k, s]) => ({ name: s.name, ...Object.fromEntries(r.allocation.filter((x) => x.scenario === k).map((x) => [x.strategy, x[m]])) }));
  const noise = r.noise.filter((x) => x.scenario === scenario);

  return (
    <>
      <h1>Results</h1>
      <p className="lead">{r.findings.summary}</p>

      <section>
        <h2>1. Which model forecasts best?</h2>
        <p className="answer">{r.findings.rq1}</p>
        <div className="actions">
          <label>Hospital data <select value={data} onChange={(e) => setData(e.target.value)}><option value="isfahan">Isfahan, Iran</option><option value="iowa">Iowa, USA</option></select></label>
          <label>Forecast for <select value={horizon} onChange={(e) => setHorizon(e.target.value)}>{Object.entries(HORIZONS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
        </div>
        <div className="scroll"><table>
          <thead><tr><th>Model</th><th>Daily MAE</th><th>Daily RMSE</th><th>Daily MAPE</th><th>Hourly MAE</th><th>Hourly RMSE</th><th>In 10–90% range</th></tr></thead>
          <tbody>{models.map((m) => (
            <tr key={m.model} className={m.model === r.chosen[data] ? "best" : ""}><td>{m.label}{m.model === r.chosen[data] ? " (chosen)" : ""}</td><td>{n(m.daily_MAE, 2)}</td><td>{n(m.daily_RMSE, 2)}</td><td>{n(m.daily_MAPE)}%</td><td>{n(m.hourly_MAE, 3)}</td><td>{n(m.hourly_RMSE, 3)}</td><td>{n(m.hourly_coverage, 0)}%</td></tr>
          ))}</tbody>
        </table></div>
        <p className="key">Lower is better, except the last column, which should be near 80%. Daily columns measure total arrivals per day. Sorted by daily MAE on about six months the models never saw. The highlighted model was chosen in advance on separate validation months, and the agents use it. *Extra simple baseline: the average of the same hour over the last 28 days.</p>
      </section>

      <section>
        <h2>2. Do forecasts help the agents?</h2>
        <p className="answer">{r.findings.rq2}</p>
        <div className="charts">
          {Object.entries(METRICS).map(([m, [name, unit]]) => (
            <figure key={m}>
              <figcaption>{name}<small>{unit}, lower is better</small></figcaption>
              <ResponsiveContainer width="100%" height={230}>
                <BarChart data={chart(m)} margin={{ top: 16, right: 4, left: -18, bottom: 0 }} barGap={2}>
                  <CartesianGrid vertical={false} stroke="#e7e7e7" />
                  <XAxis dataKey="name" tick={axis} tickLine={false} axisLine={{ stroke: "#c2c2c2" }} interval={0} />
                  <YAxis tick={axis} tickLine={false} axisLine={false} />
                  <Tooltip formatter={(v) => v.toFixed(1)} cursor={{ fill: "#f4f7fa" }} />
                  <Legend iconType="square" formatter={(v) => <span style={{ color: "#191919", fontSize: 12 }}>{v}</span>} />
                  {Object.entries(STRATEGIES).map(([k, s]) => (
                    <Bar key={k} dataKey={k} name={`${k} ${s.name.split(" ")[0]}`} fill={s.color} radius={[4, 4, 0, 0]} isAnimationActive={false}>
                      <LabelList dataKey={k} position="top" formatter={(v) => Math.round(v)} style={{ fontSize: 11, fill: "#191919" }} />
                    </Bar>
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </figure>
          ))}
        </div>
        <h3 style={{ marginTop: "1.6rem" }}>Forecast-aware (C) compared with reactive (B)</h3>
        <div className="scroll"><table>
          <thead><tr><th>Measure</th>{Object.values(SCENARIOS).map((s) => <th key={s.name}>{s.name}</th>)}</tr></thead>
          <tbody>{Object.entries(METRICS).map(([m, [name]]) => (
            <tr key={m}><td>{name}</td>{Object.keys(SCENARIOS).map((k) => {
              const d = r.differences.find((x) => x.scenario === k && x.metric === m && x.comparison === "C - B");
              return <td key={k}>{d.difference > 0 ? "+" : ""}{n(d.difference)} ({n(d.ci_low)} to {n(d.ci_high)}){d.clear ? (d.difference < 0 ? " better" : " worse") : ""}</td>;
            })}</tr>
          ))}</tbody>
        </table></div>
        <p className="key">Averages over 30 random runs per scenario, with the same patients for every strategy. Brackets: 95% interval. No word after the bracket means no clear difference.</p>
      </section>

      <section>
        <h2>3. What if the forecast is wrong?</h2>
        <p className="answer">{r.findings.rq3}</p>
        <div className="actions"><label>Scenario <select value={scenario} onChange={(e) => setScenario(e.target.value)}>{Object.entries(SCENARIOS).map(([k, s]) => <option key={k} value={k}>{s.name}</option>)}</select></label></div>
        <div className="scroll"><table>
          <thead><tr><th>Forecast given to the agents</th><th>Forecast error</th><th>Average wait</th><th>Most urgent</th><th>Transfers</th><th>Overflow events</th></tr></thead>
          <tbody>{noise.map((x) => (
            <tr key={x.forecast} className={x.forecast === "model" ? "best" : ""}><td>{x.forecast === "model" ? "our model" : x.forecast === "none (B)" ? "none (reactive agents)" : x.forecast === "perfect" ? "perfect knowledge of expected demand" : x.forecast}</td><td>{x.forecast_error == null ? "–" : `${n(x.forecast_error, 0)}%`}</td><td>{n(x.wait_mean)} min</td><td>{n(x.wait_urgent)} min</td><td>{n(x.transfers)}</td><td>{n(x.overflow_events)}</td></tr>
          ))}</tbody>
        </table></div>
        <p className="key">Averages over 20 random runs. The highlighted row uses our model unchanged.</p>
      </section>

      <section className="text">
        <h2>Limits</h2>
        <ul>{r.findings.limits.map((t) => <li key={t}>{t}</li>)}</ul>
      </section>
    </>
  );
}
