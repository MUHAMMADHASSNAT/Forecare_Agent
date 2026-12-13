export default function Home() {
  return (
    <>
      <h1>Can forecasts stop hospitals from overflowing?</h1>
      <p className="lead">
        ForeCare-Agents predicts emergency arrivals up to 72 hours ahead. Software agents use those predictions to share beds,
        ICU places and ambulances between five Islamabad hospitals, in simulation.
      </p>
      <div className="actions">
        <a className="button" href="#/live">Run a scenario</a>
        <a className="button plain" href="#/results">See the results</a>
      </div>

      <section className="text">
        <h2>The problem</h2>
        <p>
          When an emergency department is full, patients wait or are moved to another hospital. Ambulance crews often choose by
          distance, without knowing which hospital has room. Most systems react only once a hospital is already full.
        </p>
      </section>

      <section>
        <h2>Research questions</h2>
        <div className="three">
          <div><h3>1. Which model forecasts best?</h3><p>Seasonal naive, SARIMA, XGBoost, LSTM and a Temporal Fusion Transformer, compared on real data from two hospitals.</p></div>
          <div><h3>2. Do forecasts help the agents?</h3><p>Forecast-aware agents against nearest-hospital routing and agents that only see the current load.</p></div>
          <div><h3>3. What if the forecast is wrong?</h3><p>We add controlled errors to the forecasts and measure how decisions change.</p></div>
        </div>
      </section>

      <section>
        <h2>How it works</h2>
        <div className="three">
          <div><h3>Hospital agents</h3><p>One per hospital. Each tracks beds and can hold some for the most urgent patients when a peak is coming.</p></div>
          <div><h3>Routing agent</h3><p>Chooses a hospital for each ambulance by weighing driving time against the expected wait.</p></div>
          <div><h3>Coordinator agent</h3><p>Sees all five hospitals and can move stable patients away from one that is filling up.</p></div>
        </div>
        <p className="key">Every number and decision comes from tested Python code. A language model can only reword an explanation.</p>
      </section>

      <section className="text">
        <h2>What is real and what is not</h2>
        <p>
          <strong>Real:</strong> 285,000 emergency visits from hospitals in Isfahan (Iran) and Iowa (USA), used to train and test the
          forecasts; hospital locations; and the Islamabad road network.
        </p>
        <p>
          <strong>Assumed or simulated:</strong> every patient on this site, and the number of emergency beds, ICU places and ambulances.
          We found no public figures for these, and no public emergency data from Pakistan.
        </p>
      </section>
    </>
  );
}
