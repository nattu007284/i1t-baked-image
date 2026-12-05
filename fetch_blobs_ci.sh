#!/bin/bash
# CI variant of fetch_blobs.sh: fetch the base image
# (ghcr.io/saladtechnologies/comfyui-api) manifest + blobs anonymously.
# The image is public, so no PAT is needed: ghcr issues an anonymous
# pull token for public packages.
# Layout produced (relative to $CI_WORKDIR, default $PWD):
#   oci-base/manifest.json, oci-base/index.json, oci-base/oci-layout,
#   oci-base/blobs/sha256/<config + layer blobs>
set -eu
WORKDIR="${CI_WORKDIR:-$PWD}"
cd "$WORKDIR"
IMAGE="${BASE_IMAGE:-saladtechnologies/comfyui-api}"
TAG="${BASE_TAG:-comfy0.7.0-api1.16.1-torch2.8.0-cuda12.8-devel}"
mkdir -p oci-base/blobs/sha256 logs

TOKEN=$(curl -s "https://ghcr.io/token?scope=repository:${IMAGE}:pull" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])')
export TOKEN

# Fetch the manifest for the tag; if it is an index (manifest list),
# resolve the linux/amd64 manifest digest and fetch that instead.
python3 - "$IMAGE" "$TAG" <<'PYEOF'
import json, os, sys, urllib.request

image, tag = sys.argv[1], sys.argv[2]
token = os.environ['TOKEN']
ACCEPT = ', '.join([
    'application/vnd.oci.image.manifest.v1+json',
    'application/vnd.docker.distribution.manifest.v2+json',
    'application/vnd.oci.image.index.v1+json',
    'application/vnd.docker.distribution.manifest.list.v2+json',
])

def get(url):
    req = urllib.request.Request(url, headers={
        'Authorization': f'Bearer {token}', 'Accept': ACCEPT})
    with urllib.request.urlopen(req) as r:
        return json.load(r)

doc = get(f'https://ghcr.io/v2/{image}/manifests/{tag}')
if 'manifests' in doc:  # index / manifest list -> pick linux/amd64
    digest = next(m['digest'] for m in doc['manifests']
                  if m.get('platform', {}).get('os') == 'linux'
                  and m.get('platform', {}).get('architecture') == 'amd64')
    doc = get(f'https://ghcr.io/v2/{image}/manifests/{digest}')
with open('oci-base/manifest.json', 'w') as f:
    json.dump(doc, f, indent=2)
print('manifest config:', doc['config']['digest'],
      'layers:', len(doc['layers']))
PYEOF

printf '{"imageLayoutVersion":"1.0.0"}' > oci-base/oci-layout
cat > oci-base/index.json <<'EOF'
{"schemaVersion":2,"mediaType":"application/vnd.oci.image.index.v1+json","manifests":[]}
EOF

dl_blob() {
  local digest="$1" size="$2"
  local sha="${digest#sha256:}"
  local dest="oci-base/blobs/sha256/$sha"
  if [ -f "$dest" ] && [ "$(stat -c%s "$dest")" = "$size" ]; then echo "SKIP $sha"; return 0; fi
  local try
  for try in 1 2 3 4 5; do
    curl -sL -C - --retry 3 --retry-delay 3 --connect-timeout 30 \
      -H "Authorization: Bearer $TOKEN" \
      "https://ghcr.io/v2/${IMAGE}/blobs/$digest" -o "$dest" || true
    if [ "$(stat -c%s "$dest" 2>/dev/null || echo 0)" = "$size" ]; then break; fi
    sleep 3
  done
  local got=$(stat -c%s "$dest" 2>/dev/null || echo 0)
  if [ "$got" != "$size" ]; then echo "SIZE_FAIL $sha got=$got want=$size"; return 1; fi
  local actual=$(sha256sum "$dest" | cut -d' ' -f1)
  if [ "$actual" != "$sha" ]; then echo "SHA_FAIL $sha actual=$actual"; return 1; fi
  echo "OK $sha $size"
}
export IMAGE TOKEN
export -f dl_blob
python3 - <<'PYEOF' > oci-base/blob_list.txt
import json
m = json.load(open('oci-base/manifest.json'))
print(m['config']['digest'], m['config']['size'])
for l in m['layers']:
    print(l['digest'], l['size'])
PYEOF
xargs -a oci-base/blob_list.txt -P 4 -L1 bash -c 'dl_blob "$@"' _ \
  >> logs/fetch_blobs.log 2>&1
echo "BLOBS_DONE" >> logs/fetch_blobs.log
tail -5 logs/fetch_blobs.log
