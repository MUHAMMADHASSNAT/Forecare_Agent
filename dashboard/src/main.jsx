import { lazy, StrictMode, Suspense, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import Home from "./Home.jsx";
import "./style.css";

const Live = lazy(() => import("./Live.jsx"));
const Results = lazy(() => import("./Results.jsx"));
const PAGES = { "": ["Project", Home], live: ["Simulation", Live], results: ["Results", Results] };
const current = () => {
  const k = window.location.hash.replace(/^#\/?/, "");
  return k in PAGES ? k : "";
};

function App() {
  const [page, setPage] = useState(current);
  useEffect(() => {
    const go = () => { setPage(current()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", go);
    return () => window.removeEventListener("hashchange", go);
  }, []);
  const Page = PAGES[page][1];
  return (
    <>
      <header className="top">
        <a className="brand" href="#/">ForeCare-Agents</a>
        <nav aria-label="Main">
          {Object.entries(PAGES).map(([k, [name]]) => (
            <a key={k} href={`#/${k}`} aria-current={k === page ? "page" : undefined}>{name}</a>
          ))}
        </nav>
      </header>
      <p className="notice">
        Simulated data only. Hospital names and locations are real; patients, loads and emergency capacities are not.
      </p>
      <main><Suspense fallback={<p className="pad">Loading…</p>}><Page /></Suspense></main>
      <footer>Final Year Project, BS Computer Science. Not for medical use. Map data © OpenStreetMap contributors.</footer>
    </>
  );
}

createRoot(document.getElementById("root")).render(<StrictMode><App /></StrictMode>);
