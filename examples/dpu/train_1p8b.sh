#!/bin/bash
# Train Qwen1.5-1.8B with llamafactory + compcheck checkpoint engine.
# Usage:
#   ./train_1p8b.sh                          # use the YAML defaults
#   ./train_1p8b.sh max_steps=4 save_steps=2 # override YAML keys before training
#   ./train_1p8b.sh checkpoint_engine=torch output_dir=saves/foo
#   GPUS=0,1 CUDA_DEV=1 ./train_1p8b.sh      # env knobs
set -e

cd "$(dirname "$0")"

BASE_YAML="${BASE_YAML:-examples/dpu/qwen15_18b_pt_oscar_z1_compcheck.yaml}"
CFG_DIR="saves/qwen15-18b/bench/run_cfg"
GPUS="${GPUS:-4,5,6,7}"
LOG="${LOG:-train_run.log}"

mkdir -p "$CFG_DIR"
CFG="$CFG_DIR/run_$(date +%Y%m%d_%H%M%S).yaml"
cp "$BASE_YAML" "$CFG"

for kv in "$@"; do
    case "$kv" in
        *=*) ;;
        *) echo "usage: $0 [key=value ...] (e.g. max_steps=4 save_steps=2)"; exit 1 ;;
    esac
    k="${kv%%=*}"; v="${kv#*=}"
    "$(dirname "$0")/bin/python" - "$CFG" "$k" "$v" <<'PY'
import sys, yaml
cfg_path, k, v = sys.argv[1], sys.argv[2], sys.argv[3]
vl = v.lower()
if vl in ("true", "yes"):
    val = True
elif vl in ("false", "no"):
    val = False
elif vl in ("null", "none", ""):
    val = None
else:
    try:
        val = int(v)
    except ValueError:
        try:
            val = float(v)
        except ValueError:
            val = v
with open(cfg_path) as f:
    cfg = yaml.safe_load(f)
cfg[k] = val
with open(cfg_path, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
print(f"[cfg] {k} = {val!r}")
PY
done

echo "[run] cfg=$CFG  log=$LOG"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES="$GPUS" \
PATH="$(dirname "$0")/bin:$PATH" \
nohup "$(dirname "$0")/bin/llamafactory-cli" train "$CFG" > "$LOG" 2>&1 &
echo "[run] pid=$!"
