#!/bin/bash
# Parallel chunked download of the V7F2 partial-bake model set (design
# plan A, 2026-12-07): everything the V7F2 boot downloads EXCEPT the two
# 14B diffusion models (28.59 GB), which stay runtime downloads.
# URLs and expected sizes are copied verbatim from the dl lines of
# stage1/boot_video_v7f2.sh, so the baked files are byte-identical to
# what the boot would fetch (dl_file skips on exact size match).
# Layout under $CI_WORKDIR/models-v7f2/<subdir>/<file> mirrors the boot
# destination /opt/ComfyUI/models/<subdir>/<file>.
# Chunk-level resume: partial chunk files are resumed via adjusted ranges.
set -u
BASE="${CI_WORKDIR:-$PWD}/models-v7f2"
LOG="${CI_WORKDIR:-$PWD}/logs/dl_models_v7f2.log"
mkdir -p "$(dirname "$LOG")"
mkdir -p "$BASE/text_encoders" "$BASE/vae" "$BASE/loras" "$BASE/SEEDVR2"
: >> "$LOG"

fetch_chunk() {
  local url="$1" s="$2" e="$3" part="$4"
  local want=$((e - s + 1)) have=0
  [ -f "$part" ] && have=$(stat -c%s "$part")
  if [ "$have" = "$want" ]; then return 0; fi
  if [ "$have" -gt "$want" ]; then rm -f "$part"; have=0; fi
  local ns=$((s + have)) try
  for try in 1 2 3 4 5; do
    curl -sL --retry 3 --retry-delay 3 --connect-timeout 30 \
         -r "$ns-$e" "$url" >> "$part" || true
    have=$(stat -c%s "$part" 2>/dev/null || echo 0)
    if [ "$have" = "$want" ]; then return 0; fi
    if [ "$have" -gt "$want" ]; then rm -f "$part"; have=0; fi
    ns=$((s + have)); sleep 3
  done
  return 1
}
export -f fetch_chunk

fetch() {
  local url="$1" dest="$2" total="$3"
  if [ -f "$dest" ] && [ "$(stat -c%s "$dest")" = "$total" ]; then
    echo "$(date +%T) SKIP(done) $dest" >> "$LOG"; return 0
  fi
  local t0=$(date +%s)
  local chunk=$((256*1024*1024))
  local n=$(( (total + chunk - 1) / chunk ))
  if [ "$n" -le 1 ]; then
    local try
    for try in 1 2 3 4 5; do
      curl -sL -C - --retry 3 --retry-delay 3 --connect-timeout 30 -o "$dest" "$url" || true
      [ "$(stat -c%s "$dest" 2>/dev/null || echo 0)" = "$total" ] && break
      sleep 3
    done
  else
    local tmpd="$dest.parts" i s e
    mkdir -p "$tmpd"
    : > "$tmpd/jobs.txt"
    for i in $(seq 0 $((n-1))); do
      s=$((i*chunk)); e=$(( (i+1)*chunk - 1 )); [ $e -ge $total ] && e=$((total-1))
      echo "$url $s $e $tmpd/part_$(printf %04d $i)" >> "$tmpd/jobs.txt"
    done
    if ! xargs -a "$tmpd/jobs.txt" -P 6 -L1 bash -c 'fetch_chunk "$@"' _ ; then
      echo "$(date +%T) CHUNK_FAIL $dest" >> "$LOG"; return 1
    fi
    cat "$tmpd"/part_* > "$dest"
    rm -rf "$tmpd"
  fi
  local got=$(stat -c%s "$dest" 2>/dev/null || echo 0) t1=$(date +%s)
  if [ "$got" = "$total" ]; then
    local dt=$((t1-t0)); [ $dt -lt 1 ] && dt=1
    echo "$(date +%T) OK $dest bytes=$got secs=$dt rate_MBps=$(( total / dt / 1048576 ))" >> "$LOG"
    return 0
  fi
  echo "$(date +%T) SIZE_MISMATCH $dest got=$got want=$total" >> "$LOG"
  return 1
}

HF="https://huggingface.co"
WAN="$HF/Comfy-Org/Wan-2.2/resolve/main/split_files"
fetch "$WAN/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
      "$BASE/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" 6735906897 || exit 1
fetch "$WAN/vae/wan_2.1_vae.safetensors" \
      "$BASE/vae/wan_2.1_vae.safetensors" 253815318 || exit 1
fetch "$WAN/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors" \
      "$BASE/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors" 1226977424 || exit 1
fetch "$WAN/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors" \
      "$BASE/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors" 1226977424 || exit 1
fetch "$HF/jerd16/assertive_cowgirl_wan2.2/resolve/main/Wan22-I2V-HIGH-Hip_Slammin_Assertive_Cowgirl.safetensors" \
      "$BASE/loras/Wan22-I2V-HIGH-Hip_Slammin_Assertive_Cowgirl.safetensors" 306847760 || exit 1
fetch "$HF/jerd16/assertive_cowgirl_wan2.2/resolve/main/Wan22-I2V-LOW-Hip_Slammin_Assertive_Cowgirl.safetensors" \
      "$BASE/loras/Wan22-I2V-LOW-Hip_Slammin_Assertive_Cowgirl.safetensors" 306847752 || exit 1
fetch "$HF/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b_fp8_e4m3fn.safetensors" \
      "$BASE/SEEDVR2/seedvr2_ema_3b_fp8_e4m3fn.safetensors" 3391544696 || exit 1
fetch "$HF/numz/SeedVR2_comfyUI/resolve/main/ema_vae_fp16.safetensors" \
      "$BASE/SEEDVR2/ema_vae_fp16.safetensors" 501324814 || exit 1
echo "$(date +%T) ALL_DONE" >> "$LOG"
