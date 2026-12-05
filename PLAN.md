# Plan

## Goal
Build a self-operating service that estimates, once per trading session, the probability that NVDA closes higher on the next session. The service runs unattended, validates its data, watches for drift, retrains safely, and reports its own health.

## Approach
- **Data:** a single NVDA daily-bar dataset, validated before use and versioned with DVC.
- **Model:** a CPU-friendly classifier compared against a simple baseline using past-only (walk-forward) evaluation. Models are tracked in MLflow and promoted only when they pass a fixed quality check.
- **Service:** a REST API with an agent that fetches data, checks it, predicts, submits, and records what it did.
- **Operations:** Docker Compose for deployment, Prometheus, Grafana and Alertmanager for monitoring, GitHub Actions for tests and image builds.

## Parts
1. **Data, model and lifecycle:** data pipeline and validation, features and labels, model training and evaluation, model registry with promotion and fallback.
2. **Agent, API and deployment:** market API client, idempotent submissions, drift handling, automatic retraining, REST endpoints, containers.
3. **Monitoring, CI/CD and documentation:** dashboards and alerts, automated tests and image publishing, final documentation and evidence.

## Working method
Each step is implemented, tested, then committed on its own. Work happens on feature branches and is merged through pull requests.

## Main risks
- Financial direction is close to random, so the model is judged against a baseline and kept conservative.
- Bad or shifted data can appear unannounced, so validation and drift checks run on every event.
- Limited laptop memory, so every container has a resource limit.

This plan is updated as the work progresses.
