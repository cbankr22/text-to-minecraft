#!/usr/bin/env bash
# Full Quartz 64^3 End-to-End Training Pod (4-GPU recommended, 2-GPU fallback).
#
# Stages (all resumable via marker files in W=/root/w):
#   setup  unpack code + 1,756 existing Gate 1 builds + obj50k + base builds64.bin, install deps
#   smoke  5-min end-to-end verification of gen -> prep_s1 -> train_s1 -> append_s2 -> train_s2 -> eval
#   gen    4-GPU parallel TRELLIS-text-large (12-step) generation up to 36,000 full 64^3 builds
#   prep   encode all kept builds for Stage 1 (merged with obj50k) + append to Stage 2 builds64.bin
#   train  4-GPU parallel training:
#            GPU 0: Stage 1 Arm A (lr 8e-5,  70/30 -> 90% cooldown, Objaverse-preserving)
#            GPU 1: Stage 1 Arm B (lr 1.3e-4, 80/20 -> 95% cooldown, bold TRELLIS shapes)
#            GPU 2: Stage 2 Arm A (QuartzRefiner64 standard, 75/25 -> 90% cooldown)
#            GPU 3: Stage 2 Arm B (QuartzRefiner64 --shape-boost --p-morph 0.15, 85/15 -> 95%)
#   eval   dump all 56 eval prompts for all 4 (Stage 1 x Stage 2) combos + slim fp16 weights + tars
#
# Safety: hard self-stop GUARD_H hours after launch; home WMI watcher backs up teacher builds
# hourly and fetches + terminates immediately on DONE.
set -euo pipefail
shopt -s nullglob
W=${W:-/root/w}
mkdir -p "$W"
LOG=$W/full.log
exec > >(tee -a "$LOG") 2>&1
eval "$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')" || true

GUARD_H=${GUARD_H:-18}
GEN_H=${GEN_H:-10.5}
TRAIN_H=${TRAIN_H:-5.5}
STAGES=${STAGES:-smoke gen prep train eval}
GEN_STEPS=${GEN_STEPS:-12}
S2_BATCH=${S2_BATCH:-8}
S2_ACCUM=${S2_ACCUM:-2}

( sleep $((GUARD_H * 3600)); echo "== $(date) ${GUARD_H}h guard: stopping pod"; runpodctl stop pod "${RUNPOD_POD_ID:-}" ) >/dev/null 2>&1 &

finish() {
    local rc=$?
    cd "$W"
    echo "== $(date) packaging final artifacts (rc=$rc)"
    rm -f result.tar
    tar -cf result.tar full.log *.log \
        runs/*/log.jsonl runs/*/samples_*.png runs/*/preview_*.png \
        teacher/speed_*.json s1_codes/meta.json \
        code/data/quartz2/eval/qf_* 2>/dev/null || true
    if [ -d "$W/teacher/blocks" ] && [ ! -f "$W/teacher_blocks.tar" ]; then
        tar -cf "$W/teacher_blocks.tar" -C "$W/teacher" blocks 2>/dev/null || true
    fi
    cp result.tar /workspace/result.tar 2>/dev/null || true
    touch DONE
    echo "== $(date) DONE (exit $rc) | result=$(du -h result.tar 2>/dev/null | cut -f1) | blocks=$(ls "$W/teacher/blocks" 2>/dev/null | wc -l)"
}
trap finish EXIT
has() { [[ " $STAGES " == *" $1 "* ]]; }

# -------------------------------------------------------------------------------------- setup
echo "== $(date) setup (STAGES='$STAGES' GEN_H=$GEN_H TRAIN_H=$TRAIN_H GUARD_H=$GUARD_H)"
if [ ! -f "$W/setup.done" ]; then
    rm -rf "$W/code" "$W/s2_base" "$W/runs" && mkdir -p "$W/code" "$W/s2_base" "$W/runs" "$W/teacher/blocks"
    tar -xzf "$W/up/qf_code.tar.gz" -C "$W/code"
    mkdir -p "$W/code/data/runs/flow_big" "$W/code/data/runs/vqvae32b" "$W/code/data/quartz_full/obj50k"
    cp "$W/up/flow_big_best.pt" "$W/code/data/runs/flow_big/best.pt"
    cp "$W/up/vqvae32b_last.pt" "$W/code/data/runs/vqvae32b/last.pt"
    ln -sf "$W/up/obj50k_codes.npy" "$W/code/data/quartz_full/obj50k/codes.npy"
    ln -sf "$W/up/builds64.bin" "$W/s2_base/builds64.bin"
    ln -sf "$W/up/index.npy" "$W/s2_base/index.npy"
    ln -sf "$W/up/meta.json" "$W/s2_base/meta.json"
    if [ -f "$W/up/g1_blocks.tar" ]; then
        tar -xf "$W/up/g1_blocks.tar" -C "$W/teacher"
        echo "Pre-seeded $(ls "$W/teacher/blocks" | wc -l) existing Gate 1 builds"
    fi

    cat > "$W/constraints.txt" <<'EOF'
torch==2.5.1+cu124
torchvision==0.20.1+cu124
xformers==0.0.28.post3
accelerate==1.2.1
sympy==1.13.1
numpy==2.0.2
EOF
    pip install -q --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
    pip install -q --no-cache-dir -c "$W/constraints.txt" xformers==0.0.28.post3 --index-url https://download.pytorch.org/whl/cu124
    pip install -q --no-cache-dir -c "$W/constraints.txt" spconv-cu124==2.3.8 transformers==4.46.3 \
        accelerate==1.2.1 sympy==1.13.1 easydict imageio rembg onnxruntime opencv-python-headless scipy \
        safetensors huggingface_hub plyfile trimesh pillow nbtlib \
        "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"
    touch "$W/setup.done"
fi

python -c "import torch, xformers, spconv; print('torch', torch.__version__, 'gpus', torch.cuda.device_count(), torch.cuda.get_device_name(0), f'{torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB')"
NG=$(python -c "import torch; print(torch.cuda.device_count())")
nproc; free -g | head -2; df -h / | tail -1
export ATTN_BACKEND=xformers SPCONV_ALGO=native PYTHONUNBUFFERED=1
cd "$W/code"
python -c "import sys; sys.path.insert(0, 'scripts'); import quartz_teacher, teacher_blocks, ttmc.quartz_refine, ttmc.flow, ttmc.t2v, ttmc.vqvae; print('all imports ok')"
python -c "from ttmc.t2v import TextEncoder; TextEncoder('cuda'); print('CLIP ready')"
EV=data/quartz2/eval

# -------------------------------------------------------------------------------------- smoke (~5 min)
if has smoke && [ ! -f "$W/smoke.done" ]; then
    echo "== $(date) smoke (full end-to-end check)"
    rm -rf "$W/smoke" && mkdir -p "$W/smoke"
    # 1. Generate 4 builds with 12-step teacher
    python scripts/quartz_teacher.py teacher --prompts "$EV/prompts.json" --out "$W/smoke/teacher" \
        --size large --steps "$GEN_STEPS" --limit 4 --batch 4 --workers 4 --tag smoke
    # 2. Prep + 10 steps of Stage 1
    python scripts/prep_quartz_s1.py --teacher "$W/smoke/teacher" \
        --objaverse data/quartz_full/obj50k --exclude /dev/null --out "$W/smoke/s1_codes" --workers 4
    python scripts/train_quartz_s1.py --codes "$W/smoke/s1_codes" --init data/runs/flow_big/best.pt \
        --tokenizer data/runs/vqvae32b/last.pt --out "$W/smoke/s1_run" --batch 8 --lr 8e-5 --warmup 3 \
        --max-steps 10 --eval-every 10 --sample-every 10
    # 3. Append + 10 steps of shape-boosted Stage 2
    python scripts/append_quartz_refine_data.py --base "$W/s2_base" --teacher "$W/smoke/teacher" \
        --exclude /dev/null --out "$W/smoke/s2_data" --workers 4
    python scripts/train_quartz_refine.py --data "$W/smoke/s2_data" --tokenizer data/runs/vqvae32b/last.pt \
        --eval-dir "$EV" --out "$W/smoke/s2_run" --batch 4 --grad-accum 1 --max-steps 10 --warmup 3 \
        --eval-every 10 --preview-every 10 --val-n 16 --workers 2 --shape-boost --p-morph 0.15
    # 4. Eval hook check
    python scripts/quartz_eval.py dump-cobble --ckpt "$W/smoke/s1_run/slim.pt" --tag smoke_s1 --prompts prompts.json
    python scripts/eval_quartz_refine.py --ckpt "$W/smoke/s2_run/best.pt" --eval-dir "$EV" \
        --srcs smoke_s1 --prefix smoke_s2 --steps 1 --batch 4
    rm -rf "$EV/smoke_s1" "$EV/smoke_s2_smoke_s1_s1" "$W/smoke"
    touch "$W/smoke.done"
    echo "== $(date) smoke PASSED"
fi

# -------------------------------------------------------------------------------------- gen (~9.7h on 4 GPUs)
if has gen && [ ! -f "$W/gen.done" ]; then
    echo "== $(date) gen: 36k TRELLIS-text-large ($GEN_STEPS steps) across $NG GPUs, budget ${GEN_H}h"
    pids=()
    for i in $(seq 0 $((NG - 1))); do
        CUDA_VISIBLE_DEVICES=$i python scripts/quartz_teacher.py teacher \
            --prompts data/quartz_full/prompts_36k.jsonl --out "$W/teacher" \
            --size large --steps "$GEN_STEPS" --batch 4 --shard "$i" --nshards "$NG" \
            --max-hours "$GEN_H" --workers 12 --log-every 50 --tag "gen_$i" \
            >> "$W/gen_$i.log" 2>&1 &
        pids+=($!)
    done
    fail=0
    for p in "${pids[@]}"; do wait "$p" || fail=1; done
    echo "Generated total builds: $(ls "$W/teacher/blocks" | wc -l)"
    [ "$fail" = 0 ] || { echo "gen had shard failure"; tail -n 20 "$W"/gen_*.log; exit 1; }
    tar -cf "$W/teacher_blocks.tar" -C "$W/teacher" blocks
    touch "$W/gen.done"
    echo "== $(date) gen DONE ($(du -h "$W/teacher_blocks.tar" | cut -f1))"
fi

# -------------------------------------------------------------------------------------- prep (~4 min)
if has prep && [ ! -f "$W/prep.done" ]; then
    echo "== $(date) prep Stage 1 + Stage 2 datasets"
    python scripts/prep_quartz_s1.py --teacher "$W/teacher" \
        --objaverse data/quartz_full/obj50k --exclude data/cobble2/eval_prompts.txt \
        --tokenizer data/runs/vqvae32b/last.pt --out "$W/s1_codes" --workers 16
    python scripts/append_quartz_refine_data.py --base "$W/s2_base" --teacher "$W/teacher" \
        --exclude data/cobble2/eval_prompts.txt --out "$W/s2_data" --workers 16
    touch "$W/prep.done"
    echo "== $(date) prep DONE"
fi

# -------------------------------------------------------------------------------------- train (~5.5h parallel)
if has train && [ ! -f "$W/train.done" ]; then
    echo "== $(date) training across $NG GPUs for ${TRAIN_H}h"
    pids=()
    if [ "$NG" -ge 4 ]; then
        # GPU 0: Stage 1 Arm A (conservative Objaverse balance 70->90, lr 8e-5)
        CUDA_VISIBLE_DEVICES=0 python scripts/train_quartz_s1.py \
            --codes "$W/s1_codes" --init data/runs/flow_big/best.pt --tokenizer data/runs/vqvae32b/last.pt \
            --out "$W/runs/s1_a" --batch 32 --lr 8e-5 --warmup 500 --hours "$TRAIN_H" \
            --trellis-weight 0.70 --cooldown-trellis-weight 0.90 --cooldown-frac 0.72 \
            --eval-every 2000 --sample-every 8000 --auto-resume > "$W/train_s1_a.log" 2>&1 &
        pids+=($!)
        # GPU 1: Stage 1 Arm B (strong TRELLIS shape focus 80->95, lr 1.3e-4)
        CUDA_VISIBLE_DEVICES=1 python scripts/train_quartz_s1.py \
            --codes "$W/s1_codes" --init data/runs/flow_big/best.pt --tokenizer data/runs/vqvae32b/last.pt \
            --out "$W/runs/s1_b" --batch 32 --lr 1.3e-4 --warmup 500 --hours "$TRAIN_H" \
            --trellis-weight 0.80 --cooldown-trellis-weight 0.95 --cooldown-frac 0.72 \
            --eval-every 2000 --sample-every 8000 --auto-resume > "$W/train_s1_b.log" 2>&1 &
        pids+=($!)
        # GPU 2: Stage 2 Arm A (standard QuartzRefiner64, 75->90)
        CUDA_VISIBLE_DEVICES=2 python scripts/train_quartz_refine.py \
            --data "$W/s2_data" --tokenizer data/runs/vqvae32b/last.pt --eval-dir "$EV" \
            --out "$W/runs/s2_a" --batch "$S2_BATCH" --grad-accum "$S2_ACCUM" --lr 3e-4 --warmup 400 \
            --hours "$TRAIN_H" --trellis-weight 0.75 --cooldown-trellis-weight 0.90 --cooldown-frac 0.72 \
            --p-partial 0.50 --p-tok 0.85 --p-jitter 0.40 --workers 4 \
            --eval-every 1000 --preview-every 2500 --auto-resume > "$W/train_s2_a.log" 2>&1 &
        pids+=($!)
        # GPU 3: Stage 2 Arm B (shape-boosted QuartzRefiner64, 85->95, morph jitter)
        CUDA_VISIBLE_DEVICES=3 python scripts/train_quartz_refine.py \
            --data "$W/s2_data" --tokenizer data/runs/vqvae32b/last.pt --eval-dir "$EV" \
            --out "$W/runs/s2_b" --batch "$S2_BATCH" --grad-accum "$S2_ACCUM" --lr 3e-4 --warmup 400 \
            --hours "$TRAIN_H" --trellis-weight 0.85 --cooldown-trellis-weight 0.95 --cooldown-frac 0.72 \
            --p-partial 0.50 --p-tok 0.85 --p-jitter 0.50 --p-morph 0.15 --shape-boost --workers 4 \
            --eval-every 1000 --preview-every 2500 --auto-resume > "$W/train_s2_b.log" 2>&1 &
        pids+=($!)
    elif [ "$NG" -ge 2 ]; then
        CUDA_VISIBLE_DEVICES=0 python scripts/train_quartz_s1.py \
            --codes "$W/s1_codes" --init data/runs/flow_big/best.pt --tokenizer data/runs/vqvae32b/last.pt \
            --out "$W/runs/s1_a" --batch 32 --lr 1.0e-4 --warmup 500 --hours "$TRAIN_H" \
            --trellis-weight 0.75 --cooldown-trellis-weight 0.92 --cooldown-frac 0.72 \
            --eval-every 2000 --sample-every 8000 --auto-resume > "$W/train_s1_a.log" 2>&1 &
        pids+=($!)
        CUDA_VISIBLE_DEVICES=1 python scripts/train_quartz_refine.py \
            --data "$W/s2_data" --tokenizer data/runs/vqvae32b/last.pt --eval-dir "$EV" \
            --out "$W/runs/s2_b" --batch "$S2_BATCH" --grad-accum "$S2_ACCUM" --lr 3e-4 --warmup 400 \
            --hours "$TRAIN_H" --trellis-weight 0.80 --cooldown-trellis-weight 0.95 --cooldown-frac 0.72 \
            --p-partial 0.50 --p-tok 0.85 --p-jitter 0.45 --p-morph 0.15 --shape-boost --workers 4 \
            --eval-every 1000 --preview-every 2500 --auto-resume > "$W/train_s2_b.log" 2>&1 &
        pids+=($!)
    else
        echo "Need at least 2 GPUs for parallel full Quartz training"; exit 1
    fi
    for p in "${pids[@]}"; do wait "$p" || echo "a training arm exited nonzero"; done
    touch "$W/train.done"
    echo "== $(date) train DONE"
fi

# -------------------------------------------------------------------------------------- eval + slim weights
if has eval && [ ! -f "$W/eval.done" ]; then
    echo "== $(date) evaluating Stage 1 + Stage 2 arms across all 56 prompts"
    S1_TAGS=()
    for arm in s1_a s1_b; do
        ckpt="$W/runs/$arm/slim.pt"
        [ -f "$ckpt" ] || ckpt="$W/runs/$arm/last.pt"
        [ -f "$ckpt" ] || continue
        for pset in prompts.json prompts_novel.json; do
            python scripts/quartz_eval.py dump-cobble --ckpt "$ckpt" --tag "qf_${arm}" --prompts "$pset"
        done
        S1_TAGS+=("qf_${arm}")
    done
    for arm in s2_a s2_b; do
        ckpt="$W/runs/$arm/best.pt"
        [ -f "$ckpt" ] || ckpt="$W/runs/$arm/last.pt"
        [ -f "$ckpt" ] || continue
        python -c "import torch; c = torch.load('$ckpt', map_location='cpu', weights_only=False); \
slim = {'ema': {k: (v.half() if v.is_floating_point() else v) for k, v in c['ema'].items()}, \
        'cfg': c['cfg'], 'step': c['step'], 'best': c.get('best', 0.0)}; \
torch.save(slim, '$W/runs/$arm/slim.pt'); print('saved slim.pt for $arm')"
        python scripts/eval_quartz_refine.py --ckpt "$ckpt" --eval-dir "$EV" \
            --srcs "${S1_TAGS[@]}" cobble g0_L25_tok --prefix "qf_${arm}" --steps 1 --occ-thresh 0.46 --batch 4
    done
    touch "$W/eval.done"
    echo "== $(date) eval DONE"
fi
echo "== $(date) ALL STAGES COMPLETE"
