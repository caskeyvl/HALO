#!/usr/bin/env bash
# Some routers (e.g. Xfinity gateways) stop forwarding LAN traffic to an idle WiFi client while its internet still
# works: the Pi becomes unreachable over SSH and the ESP32 can't post knocks. Pinging the router every 30 s keeps
# the Pi in the router's tables. Installs a systemd service that starts at boot. Run once on the Pi:
#   sudo scripts/wifi_keepalive.sh            (install)
#   sudo scripts/wifi_keepalive.sh --remove   (uninstall)
set -euo pipefail
UNIT=/etc/systemd/system/halo-wifi-keepalive.service

if [ "${1:-}" = "--remove" ]; then
    systemctl disable --now halo-wifi-keepalive 2>/dev/null || true
    rm -f "$UNIT" && systemctl daemon-reload && echo "removed"
    exit 0
fi

cat > "$UNIT" <<'EOF'
[Unit]
Description=HALO: keep the WiFi link alive by pinging the router
After=network-online.target
Wants=network-online.target

[Service]
ExecStart=/bin/sh -c 'while :; do gw=$(ip -4 route | awk "/^default/{print \\$3; exit}"); [ -n "$gw" ] && ping -c1 -W2 "$gw" >/dev/null; sleep 30; done'
Restart=always

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now halo-wifi-keepalive
echo "installed: $(systemctl is-active halo-wifi-keepalive)"
