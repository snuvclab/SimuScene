#!/bin/bash
# =============================================================================
# SimuScene — one-shot launcher: preprocessing -> stage 2 -> metrics.
#
#   bash scripts/run_all.sh --mode MODE --input PATH --out OUT_ROOT --gpus 0,1,2,3 [options]
#
# MODE
#   raw          PATH = flat dir of images (*.png/*.jpg). Full preprocessing from the raw image
#                (MoGe depth, RAM++ + VLM prompt filter, Gemini empty image, empty depth, SAM3
#                masks + VLM mask filter, SAM3D, planes, VLM wall-hang), then stage 2.
#   from-masks   PATH = released dataset root (e.g. data/genwild50). Uses the released masks,
#                depth and empty image; regenerates SAM3D meshes, planes and wall-hang, then stage 2.
#   stage2-only  PATH = dataset root that already has SAM3D meshes (e.g. the released
#                precomputed meshes). Runs stage 2 only (closest reproduction of the paper setting).
#
# Options
#   --vlm-backend NAME     claude | codex | qwen | openai | auto   (default: claude)
#   --exp NAME             experiment name (default: ours)
#   --empty-image-root DIR raw mode without GEMINI_API_KEY: take <DIR>/<scene>/gemini_empty_img/0/filled.png
#                          instead of generating it with Gemini (step 12 is skipped).
#   --pipelines FILE       per-scene preprocessing settings for raw mode (data/genwild50/pipelines.tsv)
#   --skip-preprocess      reuse an existing OUT_ROOT/preprocess
#
# Outputs
#   OUT_ROOT/preprocess/<scene>/...                  (modes raw, from-masks)
#   OUT_ROOT/stage2/<scene>/<STAGE_DIR>/post_mesh_fitting/<EXP>_{fdp_only,fdp_seq,fdp_seq_postsim}
#   OUT_ROOT/stage2/metrics_<EXP>.json               (paper-table row: ABO_fh/fo, ABO, D_mean, E_pk, Penetr)
#   OUT_ROOT/_logs/
# =============================================================================
set -eo pipefail

usage() { sed -n '2,33p' "$0"; exit 1; }
MODE=""; INPUT=""; OUT=""; GPUS=""; VLM=claude; EXP=ours; EMPTY_ROOT=""; SKIP_PP=0; PIPE_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --input) INPUT="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --gpus) GPUS="$2"; shift 2 ;;
        --vlm-backend) VLM="$2"; shift 2 ;;
        --exp) EXP="$2"; shift 2 ;;
        --empty-image-root) EMPTY_ROOT="$(realpath "$2")"; shift 2 ;;
        --skip-preprocess) SKIP_PP=1; shift ;;
        --pipelines) PIPE_ARGS=(--pipelines "$(realpath "$2")"); shift 2 ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1" >&2; usage ;;
    esac
done
[[ -z "$MODE" || -z "$INPUT" || -z "$OUT" || -z "$GPUS" ]] && usage
case "$MODE" in raw|from-masks|stage2-only) ;; *) echo "bad --mode $MODE" >&2; usage ;; esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT="$(realpath "$INPUT")"
mkdir -p "$OUT/_logs"; OUT="$(realpath "$OUT")"
PP="$OUT/preprocess"
log() { echo "[$(date +%F' '%T)] $*" | tee -a "$OUT/_logs/run_all.log"; }
pp() { bash "$REPO_ROOT/scripts/run_preprocess.sh" "$@" 2>&1 | tee -a "$OUT/_logs/preprocess.log"; }

log "SimuScene run_all: mode=$MODE input=$INPUT out=$OUT gpus=$GPUS vlm=$VLM exp=$EXP"

DATA="$PP"
if [[ "$MODE" == "stage2-only" ]]; then
    DATA="$INPUT"
elif [[ "$SKIP_PP" == 1 ]]; then
    log "reusing existing preprocessing in $PP"
elif [[ "$MODE" == "from-masks" ]]; then
    pp "$INPUT" "$PP" "$GPUS" --from-masks --vlm-backend "$VLM"
elif [[ -n "${GEMINI_API_KEY:-}" ]]; then
    pp "$INPUT" "$PP" "$GPUS" --vlm-backend "$VLM" "${PIPE_ARGS[@]}"
else
    [[ -z "$EMPTY_ROOT" ]] && { echo "raw mode needs GEMINI_API_KEY (step 12) or --empty-image-root" >&2; exit 1; }
    log "GEMINI_API_KEY not set: step 12 replaced by empty images from $EMPTY_ROOT"
    pp "$INPUT" "$PP" "$GPUS" --vlm-backend "$VLM" --steps 10,11a,11b
    for d in "$PP"/*/; do
        s="$(basename "$d")"; [[ "$s" == _* ]] && continue
        src="$EMPTY_ROOT/$s/gemini_empty_img/0/filled.png"
        [[ -f "$src" ]] || { echo "missing $src" >&2; exit 1; }
        mkdir -p "$d/gemini_empty_img/0"; cp "$src" "$d/gemini_empty_img/0/filled.png"
    done
    pp "$INPUT" "$PP" "$GPUS" --vlm-backend "$VLM" --steps 13,14,15,16,17,18,21,21b,21c,26,28 "${PIPE_ARGS[@]}"
fi
log "stage 2 on $DATA"

RUN_ROOT="$OUT/stage2" bash "$REPO_ROOT/scripts/run_stage2.sh" "$DATA" "$GPUS" "$EXP" \
    2>&1 | tee -a "$OUT/_logs/stage2.log"
log "done. metrics: $OUT/stage2/metrics_${EXP}.json"
cat "$OUT/stage2/metrics_${EXP}.json" 2>/dev/null || true
