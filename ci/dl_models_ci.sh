#!/bin/bash
# Parallel chunked download of the I1T model set from huggingface.co.
# CI variant of ../dl_models.sh: identical URLs/sizes/chunking; only the
# workdir is parameterized via $CI_WORKDIR (default $PWD).
# Chunk-level resume: partial chunk files are resumed via adjusted ranges.
set -u
BASE="${CI_WORKDIR:-$PWD}/models"
LOG="${CI_WORKDIR:-$PWD}/logs/dl_models.log"
mkdir -p "$(dirname "$LOG")"
mkdir -p "$BASE/Z-Image-Turbo/text_encoder" "$BASE/Z-Image-Turbo/vae" \
         "$BASE/Z-Image-Turbo/tokenizer" "$BASE/Z-Image-Turbo/scheduler"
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
fetch "$HF/ostris/Z-Image-De-Turbo/resolve/main/z_image_de_turbo_v1_bf16.safetensors" \
      "$BASE/z_image_de_turbo_v1_bf16.safetensors" 12309866400 || exit 1
Z="$BASE/Z-Image-Turbo"
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/text_encoder/model-00001-of-00003.safetensors" \
      "$Z/text_encoder/model-00001-of-00003.safetensors" 3957900840 || exit 1
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/text_encoder/model-00002-of-00003.safetensors" \
      "$Z/text_encoder/model-00002-of-00003.safetensors" 3987450520 || exit 1
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/vae/diffusion_pytorch_model.safetensors" \
      "$Z/vae/diffusion_pytorch_model.safetensors" 167666902 || exit 1
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/text_encoder/model-00003-of-00003.safetensors" \
      "$Z/text_encoder/model-00003-of-00003.safetensors" 99630640 || exit 1
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/model_index.json" \
      "$Z/model_index.json" 467 || exit 1
# Fix 2026-12-06 (I1T round 17): ai-toolkit's single-checkpoint load
# requires config.json at the root of the extras dir
# (/opt/muse_models/Z-Image-Turbo). The transformer's own config
# (upstream transformer/config.json) is that file.
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/transformer/config.json" \
      "$Z/config.json" 473 || exit 1
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/scheduler/scheduler_config.json" \
      "$Z/scheduler/scheduler_config.json" 173 || exit 1
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/text_encoder/config.json" \
      "$Z/text_encoder/config.json" 726 || exit 1
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/text_encoder/generation_config.json" \
      "$Z/text_encoder/generation_config.json" 239 || exit 1
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/text_encoder/model.safetensors.index.json" \
      "$Z/text_encoder/model.safetensors.index.json" 32819 || exit 1
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/tokenizer/merges.txt" \
      "$Z/tokenizer/merges.txt" 1671853 || exit 1
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/tokenizer/tokenizer.json" \
      "$Z/tokenizer/tokenizer.json" 11422654 || exit 1
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/tokenizer/tokenizer_config.json" \
      "$Z/tokenizer/tokenizer_config.json" 9732 || exit 1
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/tokenizer/vocab.json" \
      "$Z/tokenizer/vocab.json" 2776833 || exit 1
fetch "$HF/Tongyi-MAI/Z-Image-Turbo/resolve/main/vae/config.json" \
      "$Z/vae/config.json" 805 || exit 1
echo "$(date +%T) ALL_DONE" >> "$LOG"
