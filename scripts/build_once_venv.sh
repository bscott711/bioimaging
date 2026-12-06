#!/usr/bin/env bash
# Build .venv-once, the venv opym-once-roll.service runs (backfill.once_roll).
#
#   scripts/build_once_venv.sh <omw_torch commit> [venv dir]
#
# Contents, all from the uv cache (offline; ALLOW_ONLINE=1 drops --offline):
#   - scripts/once_venv_pins.txt with --no-deps (a complete pinned closure): bioimaging's
#     runtime dependencies as the production .venv has them, plus torch 2.11.0+cu128;
#   - opym editable from ../opym_local (OPYM_SRC overrides), as bioimaging's own .venv;
#   - omw_torch from ~/projects/science/omw-torch (OMW_TORCH_REPO overrides) at the given
#     commit: `git archive` of that commit, installed non-editable, so the checkout's
#     branch or working tree does not matter; the commit is recorded;
#   - bioimaging itself, editable from this checkout.
# It writes <venv>/once-venv.json (the omw_torch commit, opym path, pins sha256, date),
# which backfill.once_roll puts in every product's provenance.
#
# Refuses to touch an existing venv: remove it first (with the unit stopped).
# Regenerate the pins only when the source venvs change on purpose:
#   BIO=~/projects/science/bioimaging/.venv/bin/python CORE=~/projects/science/CORE/.venv/bin/python
#   TS='^(torch|triton|cuda-bindings|cuda-pathfinder|cuda-toolkit|nvidia-[a-z0-9-]+)=='
#   uv pip freeze --python "$BIO"  | grep -vE "^-e |$TS"                   # section 1
#   uv pip freeze --python "$CORE" | grep -E "$TS" | grep -v '^nvidia-ml-py'  # section 2
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
COMMIT=${1:?usage: $0 <omw_torch commit> [venv dir]}
VENV=${2:-$REPO/.venv-once}
OPYM=${OPYM_SRC:-$REPO/../opym_local}
OMW_REPO=${OMW_TORCH_REPO:-$HOME/projects/science/omw-torch}
PINS=$REPO/scripts/once_venv_pins.txt
PY_VERSION=${ONCE_PYTHON:-3.12.13}
OFFLINE=--offline
[ "${ALLOW_ONLINE:-0}" = 1 ] && OFFLINE=

die() { echo "build_once_venv: $*" >&2; exit 1; }
[ -e "$VENV" ] && die "$VENV exists; remove it first (systemctl --user stop opym-once-roll)"
[ -f "$OPYM/pyproject.toml" ] || die "opym not found at $OPYM (set OPYM_SRC)"
[ -f "$PINS" ] || die "pin list $PINS missing"
FULL=$(git -C "$OMW_REPO" rev-parse --verify "${COMMIT}^{commit}") || die "no commit $COMMIT in $OMW_REPO"

SRC=$(mktemp -d)
trap 'rm -rf -- "${SRC:?}"' EXIT
mkdir "$SRC/omw_torch"
git -C "$OMW_REPO" archive "$FULL" | tar -x -C "$SRC/omw_torch"
awk '/^# --- 2\./ {exit} {print}' "$PINS" > "$SRC/pins-pypi.txt"
awk 'f; /^# --- 2\./ {f = 1}' "$PINS" > "$SRC/pins-torch.txt"

set -x
uv venv $OFFLINE --python "$PY_VERSION" --prompt once "$VENV"
# two passes, as the pin sections: PyPI alone, then the torch stack with the cu128 index
# (one pass with both indexes misses the cached PyPI wheels offline)
uv pip install $OFFLINE --no-deps --python "$VENV/bin/python" -r "$SRC/pins-pypi.txt"
uv pip install $OFFLINE --no-deps --python "$VENV/bin/python" \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
  -r "$SRC/pins-torch.txt"
uv pip install $OFFLINE --no-deps --python "$VENV/bin/python" -e "$OPYM"
uv pip install $OFFLINE --no-deps --python "$VENV/bin/python" "$SRC/omw_torch"
uv pip install $OFFLINE --no-deps --python "$VENV/bin/python" -e "$REPO"
uv pip check --python "$VENV/bin/python"
set +x

"$VENV/bin/python" - "$VENV" "$FULL" "$OMW_REPO" "$OPYM" "$PINS" <<'PY'
import datetime, hashlib, json, pathlib, sys
venv, commit, omw, opym, pins = sys.argv[1:]
rec = {
    "omw_torch_commit": commit,
    "omw_torch_source": omw,
    "opym_path": str(pathlib.Path(opym).resolve()),
    "pins": pins,
    "pins_sha256": hashlib.sha256(pathlib.Path(pins).read_bytes()).hexdigest(),
    "built_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
}
pathlib.Path(venv, "once-venv.json").write_text(json.dumps(rec, indent=1) + "\n")
print(json.dumps(rec, indent=1))
PY

# smoke: the runner and everything it imports (no GPU needed)
"$VENV/bin/python" -I -c "
import torch, opym, omw_torch, zarr, ome_types, imageio
import backfill.once_roll as r
from opym.dealias_lane import ROUTE_VERSION, load_decon, run_once_prod
print('torch', torch.__version__, 'cuda build', torch.version.cuda)
print('opym', opym.__file__)
print('omw_torch', omw_torch.__file__)
print('route', ROUTE_VERSION, 'runner', r.__file__)
"
echo "built $VENV (omw_torch $FULL)"
