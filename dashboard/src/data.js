// Data access. The site works without a server: replays and results are static files.
// If VITE_API_URL is set at build time, decisions can also be explained by the API's LLM.
const API = import.meta.env.VITE_API_URL;
const file = (name) => `${import.meta.env.BASE_URL}data/${name}`;

async function json(url, options) {
  const r = await fetch(url, options);
  if (!r.ok) throw new Error(`Could not load ${url} (${r.status})`);
  return r.json();
}

export const getHospitals = () => json(file("hospitals.json"));
export const getResults = () => json(file("results.json"));
export const getReplay = (scenario, strategy, seed) => json(file(`replay_${scenario}_${strategy}_${seed}.json`));
export const canExplain = Boolean(API);
export const explain = (scenario, strategy, seed, decision) =>
  json(`${API}/api/explain`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario, strategy, seed, decision }),
  });

export const SCENARIOS = {
  normal: { name: "Normal days", text: "Usual demand" },
  peak: { name: "Seasonal peak", text: "Demand 20% higher" },
  mass_casualty: { name: "Mass casualty", text: "80 extra patients in an hour" },
};
export const STRATEGIES = {
  A: { name: "Nearest hospital", text: "No coordination", color: "#f47230" },
  B: { name: "Reactive agents", text: "Act on current load", color: "#00b894" },
  C: { name: "Forecast-aware agents", text: "Act on predicted load", color: "#257de0" },
};
export const clock = (minute) => {
  const m = Math.max(0, Math.round(minute));
  return `Day ${Math.floor(m / 1440) + 1}, ${String(Math.floor((m % 1440) / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
};
