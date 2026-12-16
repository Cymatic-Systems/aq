# Source this in every demo terminal:  source ~/aq/demo/env.sh
export DEMO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export AQ_REPO=$(dirname "$DEMO") DATA=$DEMO/data IMG=aq-demo-py

# aq: the host-built release binary
aq() { "$AQ_REPO/target/release/aq" "$@"; }

# py SCRIPT ARGS...: run demo/py/SCRIPT in a throwaway Python+Arrow container; /data is demo/data
py() { local s=$1; shift
  docker run --rm -i --user "$(id -u):$(id -g)" --network aq-demo \
    -v "$DEMO/py:/py:ro" -v "$DATA:/data" "$IMG" python "/py/$s" "$@"; }

# flight ls | flight get TICKET | flight rewind: an Arrow Flight client running on the host (pyarrow
# in demo/.venv), talking to the server container over grpc://localhost:8815.
# `flight get` writes an Arrow IPC stream to stdout, ready to pipe into aq.
flight() { "$DEMO/.venv/bin/python" "$DEMO/py/flight_client.py" "$@"; }

# every SECS 'COMMAND': rerun a command, redrawing the screen each time (like watch, but sees these functions)
every() { local n=$1; shift; local out
  while :; do out=$(eval "$*" 2>&1); clear; printf '%s  every %ss: %s\n\n%s\n' "$(date +%T)" "$n" "$*" "$out"; sleep "$n"; done; }

# flight_up: start the Arrow Flight server in the background as container aq-flight
# (also reachable from the host at grpc://localhost:8815). Watch it with: docker logs -f aq-flight
# LIVE_SPEED=8640 flight_up  replays the live feed faster (simulated seconds per real second).
flight_up() { docker run -d --name aq-flight --network aq-demo --user "$(id -u):$(id -g)" -e LIVE_SPEED \
    -p 127.0.0.1:8815:8815 -v "$DEMO/py:/py:ro" -v "$DATA:/data:ro" "$IMG" python /py/flight_server.py >/dev/null &&
  until docker logs aq-flight 2>&1 | grep -q serving; do
    [ "$(docker inspect -f '{{.State.Running}}' aq-flight 2>/dev/null)" = true ] || break; sleep 0.5
  done; docker logs aq-flight; }
