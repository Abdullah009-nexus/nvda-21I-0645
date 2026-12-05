# Monitoring stack

Prometheus (9090), Alertmanager (9093) and Grafana (3000) scrape and watch the app's `/metrics`.
Run one stack at a time (memory limits are set on every container).

Start (the app must be able to start with its usual env file):

    $env:SLACK_WEBHOOK_URL = "<your webhook>"   # supplied via environment only
    docker compose -f compose.yaml -f compose.monitoring.yaml --profile monitoring up -d

- Prometheus: http://localhost:9090 (targets, alerts)
- Alertmanager: http://localhost:9093
- Grafana: http://localhost:3000 (admin / `GRAFANA_ADMIN_PASSWORD`, default `admin` for local use);
  dashboard "NVDA Market Intelligence" is provisioned automatically.

Slack: `SLACK_WEBHOOK_URL` is read from the environment by `alertmanager/entrypoint.sh`, written to
`/tmp/slack_url` inside the container (mode 600) and referenced via `api_url_file`. It is never
committed or written to any repository file. Alertmanager refuses to start if it is empty.

Test an alert: start the mock with the `null_close` scenario so malformed events arrive;
`nvda_data_validation_failures_total` increases and `NvdaDataValidationFailures` fires within
about a minute, then appears in Slack. Stopping the app fires `NvdaAppDown` after 1 minute.
