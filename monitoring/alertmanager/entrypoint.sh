#!/bin/sh
# Writes the Slack webhook from the environment to a private file, then starts Alertmanager.
set -eu

if [ -z "${SLACK_WEBHOOK_URL:-}" ]; then
  echo "ERROR: SLACK_WEBHOOK_URL is not set or empty. Export it before starting the monitoring stack." >&2
  exit 1
fi

umask 077
printf '%s' "$SLACK_WEBHOOK_URL" > /tmp/slack_url
chmod 600 /tmp/slack_url

exec /bin/alertmanager --config.file=/etc/alertmanager/alertmanager.yml --storage.path=/alertmanager
