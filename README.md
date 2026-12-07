# ModelOps AI

A production-oriented ML lifecycle control plane. Phase 1 provides a FastAPI model registry, PostgreSQL persistence, and MLflow experiment tracking. SmartDemand AI is the first external model integration.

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

Check application health:

```powershell
Invoke-RestMethod http://localhost:8010/health/live
Invoke-RestMethod http://localhost:8010/health/ready
```

Open the MLflow UI:

```powershell
Start-Process http://localhost:5000
```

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
