#!/bin/bash
# Restart the Atelier dashboard on the Mac mini (after `git push mac main`).
# Works whether it runs as the launchd service or was started by hand.
cd "$(dirname "$0")/.." || exit 1
PORT=8765
# let a video that is being made finish first (up to 5 minutes); any still
# unfinished after that are started again automatically when Atelier comes back
for i in $(seq 1 60); do
    ls videos/.pending/*.json >/dev/null 2>&1 || break
    [ "$i" = 1 ] && echo "Waiting for the video being made to finish..."
    sleep 5
done
PID=$(lsof -ti tcp:$PORT -sTCP:LISTEN)
[ -n "$PID" ] && kill $PID
for i in $(seq 1 20); do sleep 0.5; lsof -ti tcp:$PORT -sTCP:LISTEN >/dev/null || break; done
if [ ! -f /Library/LaunchDaemons/com.aurana.photomanager.plist ]; then
    # no service installed: start it in the background ourselves
    nohup .venv/bin/python dashboard.py >> ~/Library/Logs/photomanager.log 2>&1 < /dev/null &
    disown
fi
# (with the service installed, launchd starts it again by itself)
for i in $(seq 1 30); do sleep 1; curl -s -o /dev/null http://127.0.0.1:$PORT/login && { echo "Atelier is up (pid $(lsof -ti tcp:$PORT -sTCP:LISTEN))"; exit 0; }; done
echo "Atelier did not come back - see ~/Library/Logs/photomanager.log"; tail -5 ~/Library/Logs/photomanager.log; exit 1
