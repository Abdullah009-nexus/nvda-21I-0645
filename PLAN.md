# Plan

## Goal
Build a self-operating service that estimates, once per trading session, the probability that NVDA closes higher on the next session. The service runs unattended, validates its data, watches for drift, retrains safely, and reports its own health.

## Approach
- **Data:** a single NVDA daily-bar dataset, validated before use and versioned with DVC.
- **Model:** a CPU-friendly classifier compared against a simple baseline using past-only (walk-forward) evaluation. Models are tracked in MLflow and promoted only when they pass a fixed quality check.
- **Service:** a REST API with an agent that fetches data, checks it, predicts, submits, and records what it did.
- **Operations:** Docker Compose for deployment, Prometheus, Grafana and Alertmanager for monitoring, GitHub Actions for tests and image builds.

## Drift and retraining
- **What is watched:** the newest sessions are compared with the serving model's own training history (returns, volatility, volume), and its forecasts are scored against the baseline once outcomes are known. Malformed bars are a data-quality problem, never drift.
- **When it fires:** only when a change is both statistically significant and larger than limits measured on that model's own history, and only after it repeats on consecutive events.
- **What happens:** the service switches to the baseline forecast (never abstaining on clean data), asks for a retrain when there is enough new evidence, trains in the background, and promotes the candidate only if it passes the fixed quality check. A rejected candidate leaves the baseline in place.

## Parts
1. **Data, model and lifecycle:** data pipeline and validation, features and labels, model training and evaluation, model registry with promotion and fallback.
2. **Agent, API and deployment:** market API client, idempotent submissions, drift handling, automatic retraining, REST endpoints, containers.
3. **Monitoring, CI/CD and documentation:** dashboards and alerts, automated tests and image publishing, final documentation and evidence.

## Progress
- Part 1 is complete and merged.
- Part 2 is built and tested, with a pull request open: contract mock, durable store and retrying client, drift detection, agent, REST API and containers.
- Part 3 is built: monitoring with Slack alerts (checked live), CI with image publishing, documentation and submission files. The Kubernetes bonus is deferred.
- Still to do at submission: the in-lab exercise (challenge.md), the final commit and the published image digest.

## Working method
Each step is implemented, tested, then committed on its own. Work happens on feature branches and is merged through pull requests.

## Main risks
- Financial direction is close to random, so the model is judged against a baseline and kept conservative.
- Bad or shifted data can appear unannounced, so validation and drift checks run on every event.
- Limited laptop memory, so every container has a resource limit.

This plan is updated as the work progresses.
