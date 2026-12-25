#!/usr/bin/env bash
# amd/test.sh               checks the new kernels on the card, without a model (about 3 minutes)
# amd/test.sh MODEL.gguf    the same, then reading and writing speed: Strata's kernels against the new ones, in turn (about 6 minutes more)
# Ends with a short report to paste. Logs stay in amd/results-<time>/. Stop the server first: the test needs the whole card.
# Env: EXE (build-amd/strata-nemochonk)  CTX (131072)  SIZES (4096,32768)  GEN (128)  XARGS (engine options)
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
EXE=${EXE:-$H/../build-amd/strata-nemochonk} CTX=${CTX:-131072} SIZES=${SIZES:-4096,32768} GEN=${GEN:-128} M=${1:-}
[ -x "$EXE" ] || { echo "no program at $EXE: run amd/build.sh first"; exit 1; }
[ -z "$M" ] || [ -s "$M" ] || { echo "no model at $M"; exit 1; }
O=$H/results-$(date +%Y%m%d-%H%M%S); mkdir -p "$O"; R=$O/report.txt
say() { printf '%s\n' "$*" | tee -a "$R"; }
trap '[ $? = 0 ] || echo "stopped; logs in $O"' EXIT

echo "[1] kernels, no model"
code=0; "$EXE" hiptest --json "$O/kernels.json" 2> "$O/kernels.err" | tee "$O/kernels.txt" || code=$?
verdict=$(grep '^VERDICT' "$O/kernels.txt" || true)
say "card:    $(sed -n 's/^Card: //p' "$O/kernels.txt")"
say "system:  $(uname -sr), ROCm $(cat "${ROCM_PATH:-/opt/rocm}/.info/version" 2>/dev/null || echo '?'), $(sed -n 's/^model name.*: //p' /proc/cpuinfo | head -1), $(awk '/MemTotal/ {printf "%.0f GiB of RAM", $2 / 1048576}' /proc/meminfo)"
say "program: $(sha256sum "$EXE" | cut -c1-12), commit $(git -C "$H" rev-parse --short HEAD 2>/dev/null || echo '?')"
say "kernels: ${verdict:-stopped before the end, see kernels.txt and kernels.err}"
[ $code = 0 ] || { say "speed:   not measured"; exit $code; }
[ -n "$M" ] || { echo; echo "Report: $R. With a model file as argument, the speeds are measured too."; exit 0; }

# mixer and experts at the same time while writing, as rdna3-moe-tuning sets it: same for both sides
export NCX_OVERLAP=${NCX_OVERLAP:-1} NCX_SH_EARLY=${NCX_SH_EARLY:-1}
speed() {   # label, file name, NCX_R3
  echo "[2] $1 ..."
  NCX_R3=$3 "$EXE" bench --model "$M" --ctx "$CTX" ${XARGS:-} --prompts "$H/prompts.json" --ids "2048,$SIZES" --gen "$GEN" --out "$O/$2.json" > "$O/$2.txt" 2> "$O/$2.log" || { tail -5 "$O/$2.log"; exit 1; }
  local l; l=$(printf '%-26s' "$1")
  for n in ${SIZES//,/ }; do l+=$(printf '%12s' "$(sed -n "s/^\[bench\] prefill $n tokens: .* = \([0-9.]*\) tok.*/\1/p" "$O/$2.log")"); done     # 2048 warms the kernels up: not reported
  say "$l$(printf '%12s' "$(sed -n 's/^\[bench\] decode .* = \([0-9.]*\) tok.*/\1/p' "$O/$2.log")")"
}
text() { NCX_R3=$2 "$EXE" gen --model "$M" --ctx "$CTX" ${XARGS:-} --prompts "$H/prompts.json" --first-prompt 1 --max-prompts 1 --gen 64 2> "$O/$1.log" | sed -n 's/^GEN .* tok\/s) ://p' > "$O/$1.ids"; }
say ""
say "model:   $(basename "$M"), $(stat -Lc %s "$M") bytes"
say "$(printf '%-26s' 'tokens per second'; for n in ${SIZES//,/ }; do printf '%12s' "read $n"; done; printf '%12s' 'write*')"
speed "Strata's kernels, 1" old-1 0
speed "new kernels, 1" new-1 1
speed "Strata's kernels, 2" old-2 0
speed "new kernels, 2" new-2 1
NCX_OVERLAP=0 speed "new, NCX_OVERLAP=0" new-3 1
say "* one token at a time, without the drafter"
echo "[3] text written after 32,800 tokens, both ways ..."
text old-text 0; text new-text 1
say "text:    $(paste -d' ' <(tr ' ' '\n' < "$O/old-text.ids" | grep .) <(tr ' ' '\n' < "$O/new-text.ids" | grep .) | awk '$1 != $2 {exit} {n++} END {print n + 0}') of the first 64 tokens in a row are the same with both"
echo; echo "Please paste this back:"; echo; cat "$R"
