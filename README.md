# Refinery Risk Monitor

A risk-monitoring service for refinery process units. It scores each unit from live sensor readings, forecasts the score a few steps ahead, flags anomalies and ranks likely root causes.

This was a university course project (Artificial Intelligence, 4th semester). All sensor data is **simulated**; the project has never been connected to a real plant.

## What it does

- Generates readings for eight process units (crude distillation, vacuum distillation, fluid catalytic cracking, hydrocracker, reformer, hydrotreater, alkylation, coker) and stores a risk score for each.
- Predicts the risk score as P10 / P50 / P90 quantiles for the next few steps.
- Detects anomalous readings with an ensemble of Isolation Forest, One-Class SVM and Local Outlier Factor.
- Ranks likely root causes (a time-decayed weighting of recorded causes, plus a classifier trained per unit) and explains predictions with SHAP.
- Runs Mann-Kendall trend tests, seasonality and change-point detection (`ruptures`), and mines association rules with a built-in FP-Growth implementation.
- Serves a REST API and a WebSocket feed, a dashboard (`frontend/index.html`) and an admin page (`frontend/admin.html`).

## How the risk score is produced

The models predict a stored risk score; they do not define it.

- In the live simulator, each reading is randomly assigned a status (Normal, Warning or Critical). The risk score is a base value that grows slowly with simulated wear, plus a random offset depending on the status. Sensor values are shifted to match the status.
- The sample data written by `scripts/train_advanced_models.py` takes the risk score from `RiskAssessmentEngine` (in `backend/services/data_generator.py`), which combines a wear term and a Weibull-style failure probability. The per-sensor deviation term is not used, because its history is never filled.
- The forecasting and root-cause models take 39 inputs per reading: sensor values, environment, maintenance and safety-report fields, and recent risk values. No rule such as "overdue maintenance raises risk" is written into the simulator or the scoring. Whatever the models learn about those inputs comes from the simulated data.

Model accuracy on this data therefore says little about performance on a real plant.

## Stack

Python 3.12, FastAPI, SQLAlchemy 2, Alembic, SQLite (default) or PostgreSQL, JWT (`python-jose`), scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, PyTorch (for a GAN class in the data generator). The frontend is two plain HTML files with Chart.js.

## Running it

The pinned versions in `requirements.txt` were chosen for Python 3.12.

```bash
git clone https://github.com/sepehrkhasto/refinery-risk-monitor.git
cd refinery-risk-monitor
python3.12 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env`. `.env.example` points to PostgreSQL; for SQLite use:

```env
ENVIRONMENT=development
DATABASE_URL=sqlite:///./refinery_risk.db
SECRET_KEY=change-me
CORS_ORIGINS=http://localhost:8080
```

Create the tables, an admin user, sample data and models (about 30 seconds):

```bash
alembic upgrade head
python scripts/create_admin.py
python scripts/train_advanced_models.py
```

Start the API and serve the frontend:

```bash
uvicorn backend.api.main:app --port 8000
cd frontend && python -m http.server 8080
```

Open `http://localhost:8080/index.html` and sign in. The simulator starts with the API and writes a reading for every unit every 3 seconds. API documentation is at `http://localhost:8000/api/docs`.

The dashboard calls `http://localhost:8000/api`, set by the `API` constant in `frontend/index.html` and `frontend/admin.html`, and loads Chart.js from a CDN, so it needs internet access.

## Project layout

```text
backend/
  api/          FastAPI app and routes
  auth/         password hashing, JWT, roles
  db/           models, schemas, queries
  services/     simulator, predictor, anomaly detector, root cause, SHAP, trends, association rules, auto-trainer
  websocket/    connection manager and periodic broadcast
alembic/        migrations
frontend/       dashboard and admin page
scripts/        create_admin, train_advanced_models, reset_env
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `ENVIRONMENT` | `development` | `production` rejects the default `SECRET_KEY` and `CORS_ORIGINS=*` |
| `DATABASE_URL` | `sqlite:///./refinery_risk.db` | SQLite or PostgreSQL URL |
| `SECRET_KEY` | development key | JWT signing key |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `60` | token lifetime |
| `CORS_ORIGINS` | `*` | comma-separated allowed origins |
| `PREDICTION_STEP_SECONDS` | `3` | time between forecast steps |
| `MODEL_DIR` | `backend/models` | where trained models are saved |
| `LOG_LEVEL` | `INFO` | log level |

## API

All routes are under `/api` and, except the health routes, need a token. `POST /auth/login-json` takes form fields (`username`, `password`), not JSON. The WebSocket `/ws/{unit}` takes the token as a query parameter.

| Area | Endpoints |
| --- | --- |
| Dashboard | `/stats`, `/data`, `/top-risky`, `/status-distribution`, `/alerts`, `/heatmap`, `/units` |
| Forecast | `/predict/overall`, `/predict/{unit}`, `/predict/ml/{unit}`, `/predict/accuracy/{unit}`, `/trend/{unit}` |
| Analysis | `/anomalies/{unit}`, `/shap/{unit}`, `/apriori`, `/root-cause/top`, `/root-cause/predict`, `/root-cause/complete` |
| Monitoring | `/timeline`, `/sensor-health`, `/correlation`, `/ohlc/{unit}` |
| Reports | `POST /operator-report`, `GET /operator-reports` |
| Simulation | `POST /simulate/cascade` (admin) |
| Auth | `/auth/login-json`, `/auth/register`, `/auth/logout`, user management (admin) |
| Health | `/health`, `/health/ready`, `/health/live` |

Roles are `operator`, `engineer` and `admin`. Self-registration always creates an `operator`; only an authenticated admin can assign another role.

## Known limitations

- **Simulated data only**, as described above.
- **Weak password hashing.** Passwords are stored as a salted single SHA-256, not with a slow hash such as bcrypt or Argon2. `passlib` is listed in `requirements.txt` but is not used.
- **No rate limiting.** `slowapi` is listed in `requirements.txt` but is not used.
- **No automated tests.** `tests/` is empty.
- **`GET /correlation` can fail** with a server error. On the simulated data some sensor columns are constant, which gives `NaN` values that cannot be serialised.
- **`GET /apriori`** returned no rules on the sample data.
- **No Docker setup**, and the API address is hard-coded in the frontend.
- **Retraining.** The auto-trainer retrains daily at 02:00 in-process. There is no model versioning.

## License

MIT, see [LICENSE](LICENSE).
