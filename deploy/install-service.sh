#!/bin/bash
# One-time: run Atelier as a launchd service so it starts at boot and restarts
# if it stops. Asks for the Mac password (sudo).
set -e
PLIST=com.aurana.photomanager.plist
cd "$(dirname "$0")"
sudo cp "$PLIST" /Library/LaunchDaemons/
sudo chown root:wheel /Library/LaunchDaemons/$PLIST
sudo chmod 644 /Library/LaunchDaemons/$PLIST
# stop the copy that was started by hand, so the service can take the port
PID=$(lsof -ti tcp:8765 -sTCP:LISTEN || true)
[ -n "$PID" ] && kill $PID && sleep 2
sudo launchctl bootout system/com.aurana.photomanager 2>/dev/null || true
sudo launchctl bootstrap system /Library/LaunchDaemons/$PLIST
for i in $(seq 1 30); do sleep 1; curl -s -o /dev/null http://127.0.0.1:8765/login && { echo "Service installed and running."; exit 0; }; done
echo "Service installed but not responding yet - see ~/Library/Logs/photomanager.log"
