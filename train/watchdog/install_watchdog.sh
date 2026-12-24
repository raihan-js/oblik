#!/usr/bin/env bash
# Install/restart the Oblik watchdog as a systemd USER service.
# Survives machine reboots (enable-linger) and crashes (Restart=always).
# Usage: ./install_watchdog.sh [start|stop|restart|status]
set -euo pipefail

UNIT=oblik-watchdog.service
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POD_ID_FILE="$HOME/.config/opencode/oblik-runpod/pod_id"

action="${1:-restart}"

# Ensure the unit file exists (copy from scripts dir if not installed yet).
if [ ! -f "$HOME/.config/systemd/user/$UNIT" ]; then
    cp "$SCRIPT_DIR/oblik-watchdog.service" "$HOME/.config/systemd/user/$UNIT"
fi

systemctl --user daemon-reload
systemctl --user enable "$UNIT" >/dev/null 2>&1 || true

# Lingering: start the service at boot WITHOUT a login session.
loginctl enable-linger "$(id -un)" 2>/dev/null || \
    echo "NOTE: could not enable-linger (needs polkit); run 'sudo loginctl enable-linger $USER'"

case "$action" in
    start)   systemctl --user start "$UNIT" ;;
    stop)    systemctl --user stop "$UNIT" ;;
    restart) systemctl --user restart "$UNIT" ;;
    status)  systemctl --user status "$UNIT" --no-pager; exit 0 ;;
    *) echo "usage: $0 [start|stop|restart|status]"; exit 2 ;;
esac

echo "watchdog $action OK. pod_id: $(cat "$POD_ID_FILE" 2>/dev/null || echo MISSING)"
systemctl --user is-active "$UNIT"