# Source this before the demo:  source ~/aq/demo/env.sh
export DEMO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export AQ_REPO=$(dirname "$DEMO") DATA=$DEMO/data IMG=aq-demo-py

# aq: the host-built release binary
aq() { "$AQ_REPO/target/release/aq" "$@"; }

# py SCRIPT ARGS...: run demo/py/SCRIPT in a throwaway Python+Arrow container; /data is demo/data
py() { local s=$1; shift
  docker run --rm -i --user "$(id -u):$(id -g)" \
    -v "$DEMO/py:/py:ro" -v "$DATA:/data" "$IMG" python "/py/$s" "$@"; }
