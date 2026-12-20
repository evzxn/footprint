# Footprint

CPE 595 Applied Machine Learning · course project · Evan Ciok

A neural network predicts a building's heating and cooling load from its design. The trained network is then frozen,
and Adam searches the design inputs for the lowest load under cost, site-footprint and daylight constraints. The web
app runs both in the browser.

**Live demo:** https://evzxn.github.io/footprint/

## Repository

```
data/energy_efficiency.csv        UCI Energy Efficiency dataset (Tsanas & Xifara, 2012), renamed columns
notebooks/01_data_exploration     dataset structure and plots
notebooks/02_model_training       linear baseline, neural network, validation sweep, test-set evaluation
notebooks/03_design_optimizer     frozen network + Adam on the design inputs, checks, scenarios, footprint sweep
notebooks/04_generalization       held-out glazing levels, leave-one-shape-out
src/footprint/data.py             loading, fixed 70/15/15 split, standardization
src/footprint/model.py            EnergyNet, training loop (Adam, L2, dropout, early stopping, LR decay)
src/footprint/design.py           design -> features (shape geometry), cost (illustrative unit prices), footprint
src/footprint/optimize.py         DesignOptimizer: penalty loss, batched Adam search, brute-force check
app/static/                       the web app (static site)
app/static/engine.js              forward pass, input gradients and Adam optimizer in JavaScript
app/static/model.json             exported weights, scalers and shape table
app/server.py                     optional FastAPI server: serves app/static plus /api endpoints
scripts/export_model.py           writes app/static/model.json and parity reference results
scripts/parity_test.mjs           compares engine.js with PyTorch (predictions, gradients, optimizer)
.github/workflows/pages.yml       deploys app/static to GitHub Pages on push to main
models/energy_net.{pt,json}       trained weights + scaler statistics
figures/                          figures written by the notebooks
```

## Dependencies

- Python 3.10+ with the packages in `requirements.txt` (PyTorch, NumPy, pandas, scikit-learn, matplotlib, JupyterLab,
  FastAPI/uvicorn for the optional server).
- A modern web browser to run the app. Nothing else is needed to use it.
- Node.js 18+ only if you run the JavaScript parity test (`scripts/parity_test.mjs`).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

**Notebooks**, in order (02 writes the model file used by 03, 04 and the app):

```bash
jupyter lab notebooks/
```

**App** (static site, any web server works):

```bash
cd app/static
python -m http.server 8000
# open http://127.0.0.1:8000
```

`uvicorn app.server:app --reload` serves the same page plus the Python `/api` endpoints.

**After retraining**, re-export the model for the browser and check it against PyTorch:

```bash
python scripts/export_model.py
node scripts/parity_test.mjs
```

## Usage guide

Open the live demo (or run the app locally as above). Everything happens on one screen:

1. **Set the design** in the left panel: shape (snaps to the 12 shapes in the dataset), glazing area, height (one or
   two stories), orientation and window layout. The predicted heating and cooling load on the right updates instantly.
2. **Set your constraints**, also in the left panel: construction budget, site footprint limit and minimum glazing for
   daylight. The meters on the right turn red when the current design breaks one.
3. **Read "What's driving the energy"** in the center: the network's gradient shows how one more point of glazing
   would change the load, and quick re-predictions show the effect of switching shape, height, orientation or layout.
4. **Click "Optimize design".** Adam searches 280 starting points (about 2 seconds) for the lowest-energy design that
   meets every constraint. The search path animates on the drawing and the loss curve is plotted.
5. **Compare alternatives**: click any of the next-best options under the result to load it.
6. Try tightening a constraint (for example, a site limit of 140 m²) and optimizing again to see the trade-off.

Glazing below 10% shows a "not validated" note: the network was tested on unseen designs and is less reliable there.

## Deploy (GitHub Pages)

Push the repo to GitHub, then set *Settings › Pages › Build and deployment › Source* to **GitHub Actions**. The workflow
publishes `app/static` on every push to `main`, at `https://<your-username>.github.io/<repo-name>/`.

## AI tools used

I used **Claude (Anthropic)** as a development assistant throughout the project, to:

- explore datasets and return summaries on usability and unique features,
- write and debug the data pipeline, training loop, and optimizer,
- plan the steps needed to port the network into JavaScript and write the parity test to check against PyTorch
  post-port,
- run verification experiments, such as the brute-force check, simulator check, and the held-out generalization tests,
- design frontend details of the web interface and presentation slide visuals.

I retained human-in-the-loop control throughout and made all major decisions; outputs and suggestions from Claude were
verified independently before being used.

## Citation

A. Tsanas and A. Xifara, "Accurate quantitative estimation of energy performance of residential buildings using
statistical machine learning tools," *Energy and Buildings*, vol. 49, pp. 560–567, 2012.
Dataset: UCI Machine Learning Repository, Energy Efficiency (id 242), CC BY 4.0.
