#!/usr/bin/env bash
# Write <venv>/bin/python-in-container: runs that venv's python inside the Ubuntu 24.04 image, GPU attached.
# For hosts whose glibc is older than a venv's wheels need (INSTALL_APPTAINER.md, step 4).
#
#   bash docker/make_container_python.sh <venv dir> <ubuntu2404.sif> [<workspace>]
#
# The workspace is bound at its own path, so every path inside is the same as outside. Home and /tmp are bound by
# Apptainer's default. The host network is shared, so the press still reaches the raysim worker on 127.0.0.1:5557.
# env.sh uses <venv>/bin/python-in-container in place of <venv>/bin/python whenever it exists.
set -euo pipefail
VENV=$(cd "$1" && pwd); SIF=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
WS=$(cd "${3:-$VENV/../..}" && pwd)
[ -x "$VENV/bin/python" ] || { echo "!!! $VENV/bin/python not found"; exit 1; }
[ -f "$SIF" ] || { echo "!!! $SIF not found"; exit 1; }
OUT="$VENV/bin/python-in-container"
cat > "$OUT" <<EOF
#!/usr/bin/env bash
# written by docker/make_container_python.sh: $VENV/bin/python inside $SIF
exec "\${APPTAINER_BIN:-apptainer}" exec --nv --bind "$WS" "$SIF" "$VENV/bin/python" "\$@"
EOF
chmod +x "$OUT"
echo "wrote $OUT"
