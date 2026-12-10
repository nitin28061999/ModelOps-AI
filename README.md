# ModelOps AI

A production-oriented ML lifecycle control plane built with FastAPI, PostgreSQL, and MLflow. ModelOps AI provides model registration, lifecycle tracking, health monitoring, inference analytics, drift detection, alert management, and a Streamlit monitoring dashboard. SmartDemand AI is the first external model integration.

## Architecture decisions

- SmartDemand remains an independently deployed inference service. ModelOps registers and tracks it rather than copying its model implementation.
- PostgreSQL stores ModelOps metadata and MLflow tracking records in separate databases.
- The application owns its registry tables in `modelops_app`; MLflow owns its tracking tables in `modelops`.
- MLflow artifacts use a Docker volume for local development. Kubernetes production should use S3-compatible object storage and managed PostgreSQL.
- Model versions are immutable by `(name, version)`.
- Tracking failure does not delete a committed registry record; it is visible through `tracking_status=failed`.
- Alembic owns schema changes. Production schema changes should not use `create_all()`.
- Model binaries are not copied into the registry in Phase 1. `artifact_uri` records the external SmartDemand artifact reference.

## Prerequisites

- Python 3.12 or later
- Docker Desktop with Docker Compose
- Git

## Local setup (PowerShell)

Run the following commands from the project root.

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Create and activate a Python environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The Docker Compose credentials supplied with this project are for local development only. Do not reuse them in shared or production environments.

## Database initialization

Start PostgreSQL:

```powershell
docker compose up -d postgres
```

Create the application database:

```powershell
docker compose exec postgres psql -U modelops -d postgres -c "CREATE DATABASE modelops_app OWNER modelops;"
```

**Fresh installations only:** If `modelops_app` already exists, skip the database creation command.

The `modelops` database is used by MLflow. The separate `modelops_app` database is used by the ModelOps API.

## Start the services

```powershell
docker compose up --build -d
docker compose ps
```

The API container applies Alembic migrations automatically during startup.

## Service endpoints

| Service | URL |
|---|---|
| ModelOps API | http://localhost:8010 |
| API documentation | http://localhost:8010/docs |
| Liveness | http://localhost:8010/health/live |
| Readiness | http://localhost:8010/health/ready |
| MLflow UI | http://localhost:5000 |
| Monitoring Dashboard | http://localhost:8501 |

Check application health:

```powershell
Invoke-RestMethod http://localhost:8010/health/live
Invoke-RestMethod http://localhost:8010/health/ready
```

Open the MLflow UI:

```powershell
Start-Process http://localhost:5000
```

## Monitoring dashboard

ModelOps AI includes a Streamlit dashboard for monitoring registered models through the authenticated ModelOps API.

### Dashboard capabilities

- **Operational overview:** Registered model counts and health status.
- **Model registry:** Search and inspect registered model metadata and endpoints.
- **Health monitoring:** Latest health-check results and health history.
- **Inference analytics:** Request volume, success rate, latency statistics, and trends.
- **Drift monitoring:** Configure reference feature distributions, evaluate drift, and inspect historical reports.
- **Alert management:** Filter alerts, inspect details, acknowledge alerts, and resolve incidents.

The dashboard communicates with the ModelOps API over HTTP. It does not access the database directly.

### Run locally

Install dashboard dependencies:

```powershell
python -m pip install -r dashboard\requirements.txt
```

Set the API connection settings in PowerShell:

```powershell
$env:MODELOPS_API_URL = "http://localhost:8010"
```

Load the API key from the root `.env` file without displaying it:

```powershell
$keyLine = Get-Content .env |
    Where-Object { $_ -match '^\s*MODELOPS_API_KEY\s*=' } |
    Select-Object -First 1

if (-not $keyLine) {
    throw "MODELOPS_API_KEY was not found in .env"
}

$env:MODELOPS_API_KEY = ($keyLine -replace '^\s*MODELOPS_API_KEY\s*=\s*', '').Trim().Trim('"').Trim("'")
```

Start the dashboard:

```powershell
python -m streamlit run dashboard/app.py
```

Open http://localhost:8501.

### Run with Docker Compose

Build and start the services:

```powershell
docker compose up --build -d
```

The dashboard uses the internal Docker service address `http://api:8000` and receives its API key through the `MODELOPS_API_KEY` environment variable.

Open http://localhost:8501.

Check service status:

```powershell
docker compose ps
```

View dashboard logs:

```powershell
docker compose logs --tail=60 dashboard
```

Stop the services:

```powershell
docker compose down
```

### Dashboard configuration

| Variable | Description |
|---|---|
| `MODELOPS_API_URL` | Base URL of the ModelOps API |
| `MODELOPS_API_KEY` | API authentication key |

Do not commit `.env` files or API keys. The dashboard container runs separately from the API container and uses its own dependencies from `dashboard/requirements.txt`.

## SmartDemand integration

SmartDemand runs as a separate inference service.

Configure the registration script:

```powershell
$env:MODELOPS_API_URL = "http://localhost:8010"
$env:SMARTDEMAND_API_URL = "http://localhost:8001"
```

Register the model:

```powershell
python .\scripts\register_smartdemand.py
```

Registration stores the model metadata and inference URL. It does not copy the model binary into ModelOps.

The model name and version combination must be unique. If `smartdemand-xgboost` version `1.0.0` is already registered, the API returns HTTP 409 Conflict. Do not rerun the registration script for an existing version.

## Model registry

List registered models:

```powershell
Invoke-RestMethod http://localhost:8010/api/v1/models
```

Retrieve an individual model using its UUID:

```powershell
Invoke-RestMethod http://localhost:8010/api/v1/models/{model_id}
```

## Tests

Run the test suite:

```powershell
python -m pytest -q
```

Tests use an in-memory SQLite database and mock MLflow tracking. They do not require Docker or an active SmartDemand inference service.

## Observability

The application includes:

- Structured JSON logging
- UTC timestamps and log levels
- Request correlation IDs through `X-Request-ID`
- Request ID propagation in response headers
- HTTP method, path, status code, and duration logging
- Exception logging with tracebacks
- Liveness and readiness endpoints
- Model health checks and health history
- Inference request and latency analytics
- Feature drift monitoring using population stability index (PSI)
- Alert rules, alert history, and incident lifecycle management
- Streamlit monitoring dashboard with Plotly visualizations

## Kubernetes direction

Kubernetes deployment is planned for a later phase and is not included in Phase 1.

The intended deployment separates the ModelOps API, MLflow tracking server, PostgreSQL, and SmartDemand inference service.

Production deployment considerations include:

- Kubernetes Secrets for credentials
- ConfigMaps for non-secret configuration
- Readiness and liveness probes
- CPU and memory requests and limits
- Persistent or object-backed MLflow artifact storage
- Managed PostgreSQL
- Secure service-to-service communication

Do not deploy the local Docker Compose credentials to a production cluster.
