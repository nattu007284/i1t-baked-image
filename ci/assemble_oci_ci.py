#!/usr/bin/env python3
"""CI-portable variant of assemble_oci.py.

Assembles the i1t-baked OCI image layout without docker/podman/mounts:
base image blobs (oci-base/) + one appended layer group per chunk of the
model set, written as an OCI image layout directory.

Differences from the VM-local original (assemble_oci.py):
- All paths are parameters (--base-dir / --models-dir / --out-dir), no
  hard-coded ~/workspace paths, no /tmp usage (temp files live under
  <out-dir>/../.ci-tmp or $CI_TMPDIR).
- Layer grouping: files are appended in the exact Dockerfile COPY order.
  Files >= SOLO_MIN_BYTES stay solo layers (same as the original
  one-layer-per-file layout); consecutive small files are grouped into a
  single layer. File order and destination paths are unchanged, so the
  extracted filesystem is identical to the original image.
- The tar stream is piped through `gzip -1` while hashing, so no
  intermediate uncompressed layer tar is written to disk.

NOTE on the layer-size goal: the largest model file
(z_image_de_turbo_v1_bf16.safetensors, 12.31 GB raw) compresses to
~9.87 GB at gzip -1 and ~9.7 GB at gzip -9 (measured 2026-12-05 on
256 MiB samples: ratio 0.799 / 0.790). A single file cannot be split
across OCI layers without changing the extracted filesystem, so this
layer stays ~9.87 GB. See SPLIT_NOTES.md.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile

# COPY pairs from the Dockerfile: (source relative to models dir's parent
# layout "models/...", dest path inside the image). The source paths here
# are relative to --models-dir's parent? No: relative to the image-build
# root that contains models/. In CI the checkout root plays that role:
# models live under <workdir>/models/...
COPIES = [
    ("models/z_image_de_turbo_v1_bf16.safetensors",
     "opt/muse_models/z_image_de_turbo_v1_bf16.safetensors"),
    ("models/Z-Image-Turbo/model_index.json",
     "opt/muse_models/Z-Image-Turbo/model_index.json"),
    # Fix 2026-12-06 (I1T round 17): transformer config as the
    # extras-dir root config.json (ai-toolkit single-checkpoint load
    # requires it at /opt/muse_models/Z-Image-Turbo/config.json).
    ("models/Z-Image-Turbo/config.json",
     "opt/muse_models/Z-Image-Turbo/config.json"),
    ("models/Z-Image-Turbo/scheduler/scheduler_config.json",
     "opt/muse_models/Z-Image-Turbo/scheduler/scheduler_config.json"),
    ("models/Z-Image-Turbo/text_encoder/config.json",
     "opt/muse_models/Z-Image-Turbo/text_encoder/config.json"),
    ("models/Z-Image-Turbo/text_encoder/generation_config.json",
     "opt/muse_models/Z-Image-Turbo/text_encoder/generation_config.json"),
    ("models/Z-Image-Turbo/text_encoder/model-00001-of-00003.safetensors",
     "opt/muse_models/Z-Image-Turbo/text_encoder/model-00001-of-00003.safetensors"),
    ("models/Z-Image-Turbo/text_encoder/model-00002-of-00003.safetensors",
     "opt/muse_models/Z-Image-Turbo/text_encoder/model-00002-of-00003.safetensors"),
    ("models/Z-Image-Turbo/text_encoder/model-00003-of-00003.safetensors",
     "opt/muse_models/Z-Image-Turbo/text_encoder/model-00003-of-00003.safetensors"),
    ("models/Z-Image-Turbo/text_encoder/model.safetensors.index.json",
     "opt/muse_models/Z-Image-Turbo/text_encoder/model.safetensors.index.json"),
    ("models/Z-Image-Turbo/tokenizer/merges.txt",
     "opt/muse_models/Z-Image-Turbo/tokenizer/merges.txt"),
    ("models/Z-Image-Turbo/tokenizer/tokenizer.json",
     "opt/muse_models/Z-Image-Turbo/tokenizer/tokenizer.json"),
    ("models/Z-Image-Turbo/tokenizer/tokenizer_config.json",
     "opt/muse_models/Z-Image-Turbo/tokenizer/tokenizer_config.json"),
    ("models/Z-Image-Turbo/tokenizer/vocab.json",
     "opt/muse_models/Z-Image-Turbo/tokenizer/vocab.json"),
    ("models/Z-Image-Turbo/vae/config.json",
     "opt/muse_models/Z-Image-Turbo/vae/config.json"),
    ("models/Z-Image-Turbo/vae/diffusion_pytorch_model.safetensors",
     "opt/muse_models/Z-Image-Turbo/vae/diffusion_pytorch_model.safetensors"),
]

SOLO_MIN_BYTES = 64 * 1024 * 1024  # files >= 64 MiB stay solo layers
GROUP_MAX_BYTES = 512 * 1024 * 1024  # cap for a grouped small-file layer


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


class HashingWriter:
    """File-like wrapper: forwards bytes to gzip's stdin, hashes them."""

    def __init__(self, raw):
        self.raw = raw
        self.h = hashlib.sha256()
        self.pos = 0

    def write(self, data):
        self.h.update(data)
        n = self.raw.write(data)
        if n is None:
            n = len(data)
        self.pos += n
        return n

    def flush(self):
        self.raw.flush()

    def tell(self):
        # tarfile queries tell() for record offsets; the underlying pipe
        # is not seekable, so report our own byte counter instead.
        return self.pos


def plan_groups(workdir):
    """Group COPIES (order preserved): big files solo, small files packed."""
    groups, cur, cur_bytes = [], [], 0
    for src_rel, dest in COPIES:
        size = os.path.getsize(os.path.join(workdir, src_rel))
        if size >= SOLO_MIN_BYTES:
            if cur:
                groups.append(cur)
                cur, cur_bytes = [], 0
            groups.append([(src_rel, dest)])
        else:
            if cur and cur_bytes + size > GROUP_MAX_BYTES:
                groups.append(cur)
                cur, cur_bytes = [], 0
            cur.append((src_rel, dest))
            cur_bytes += size
    if cur:
        groups.append(cur)
    return groups


def build_layer(workdir, group, tmp_dir, out_blobs):
    """Create one layer tar.gz holding `group` files. Returns
    (diff_id_hex, blob_digest_hex, blob_size)."""
    blob_tmp = os.path.join(tmp_dir, 'layer.tar.gz')
    proc = subprocess.Popen(['gzip', '-1'], stdin=subprocess.PIPE,
                            stdout=open(blob_tmp, 'wb'))
    hw = HashingWriter(proc.stdin)
    with tarfile.open(fileobj=hw, mode='w') as tf:
        seen_dirs = set()
        for src_rel, dest in group:
            src = os.path.join(workdir, src_rel)
            st = os.stat(src)
            parts = dest.split('/')[:-1]
            for i in range(len(parts)):
                d = '/'.join(parts[:i + 1]) + '/'
                if d in seen_dirs:
                    continue
                seen_dirs.add(d)
                ti = tarfile.TarInfo(d)
                ti.type = tarfile.DIRTYPE
                ti.mode = 0o755
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = 'root'
                ti.mtime = int(st.st_mtime)
                tf.addfile(ti)
            ti = tarfile.TarInfo(dest)
            ti.size = st.st_size
            ti.mode = 0o644
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = 'root'
            ti.mtime = int(st.st_mtime)
            with open(src, 'rb') as f:
                tf.addfile(ti, f)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError('gzip failed')
    diff_id = hw.h.hexdigest()
    digest = sha256_file(blob_tmp)
    size = os.path.getsize(blob_tmp)
    shutil.move(blob_tmp, os.path.join(out_blobs, digest))
    return diff_id, digest, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workdir', default='.',
                    help='root holding models/ (CI checkout root)')
    ap.add_argument('--base-dir', default='oci-base',
                    help='dir with manifest.json + blobs/sha256/')
    ap.add_argument('--out-dir', default='final-oci-ci')
    ap.add_argument('--tag', default='i1t-baked:dev')
    ap.add_argument('--tmp-dir', default=None)
    args = ap.parse_args()

    workdir = os.path.abspath(args.workdir)
    base_dir = os.path.join(workdir, args.base_dir)
    out = os.path.join(workdir, args.out_dir)
    out_blobs = os.path.join(out, 'blobs', 'sha256')
    os.makedirs(out_blobs, exist_ok=True)
    tmp_dir = args.tmp_dir or os.path.join(workdir, '.ci-tmp')
    os.makedirs(tmp_dir, exist_ok=True)
    base_blobs = os.path.join(base_dir, 'blobs', 'sha256')

    base_manifest = json.load(open(os.path.join(base_dir, 'manifest.json')))
    cfg_digest = base_manifest['config']['digest'].split(':')[1]
    config = json.load(open(os.path.join(base_blobs, cfg_digest)))

    groups = plan_groups(workdir)
    print(f'layer groups: {len(groups)} '
          f'(sizes: {[len(g) for g in groups]})', flush=True)

    new_layers = []
    for group in groups:
        diff_id, digest, size = build_layer(workdir, group, tmp_dir,
                                            out_blobs)
        new_layers.append({
            'mediaType': 'application/vnd.oci.image.layer.v1.tar+gzip',
            'digest': f'sha256:{digest}',
            'size': size,
        })
        config['rootfs']['diff_ids'].append(f'sha256:{diff_id}')
        config['history'].append({
            'created': '2026-12-05T00:00:00Z',
            'created_by': 'COPY ' + ' ; '.join(
                f'{s} /{d}' for s, d in group) + ' # buildkit',
        })
        print(f'layer [{", ".join(d for _, d in group)}]: '
              f'blob={size} diff_id={diff_id[:12]}', flush=True)

    for entry in [base_manifest['config']] + base_manifest['layers']:
        sha = entry['digest'].split(':')[1]
        src = os.path.join(base_blobs, sha)
        dst = os.path.join(out_blobs, sha)
        if not os.path.exists(dst):
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)

    cfg_bytes = json.dumps(config).encode()
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    with open(os.path.join(out_blobs, cfg_sha), 'wb') as f:
        f.write(cfg_bytes)

    manifest = {
        'schemaVersion': 2,
        'mediaType': 'application/vnd.oci.image.manifest.v1+json',
        'config': {
            'mediaType': base_manifest['config']['mediaType'],
            'digest': f'sha256:{cfg_sha}',
            'size': len(cfg_bytes),
        },
        'layers': base_manifest['layers'] + new_layers,
    }
    man_bytes = json.dumps(manifest).encode()
    man_sha = hashlib.sha256(man_bytes).hexdigest()
    with open(os.path.join(out_blobs, man_sha), 'wb') as f:
        f.write(man_bytes)

    index = {
        'schemaVersion': 2,
        'mediaType': 'application/vnd.oci.image.index.v1+json',
        'manifests': [{
            'mediaType': 'application/vnd.oci.image.manifest.v1+json',
            'digest': f'sha256:{man_sha}',
            'size': len(man_bytes),
            'annotations': {'org.opencontainers.image.ref.name': args.tag},
            'platform': {'architecture': 'amd64', 'os': 'linux'},
        }],
    }
    with open(os.path.join(out, 'index.json'), 'w') as f:
        json.dump(index, f, indent=2)
    with open(os.path.join(out, 'oci-layout'), 'w') as f:
        f.write('{"imageLayoutVersion":"1.0.0"}')

    total = sum(l['size'] for l in manifest['layers'])
    max_layer = max(l['size'] for l in manifest['layers'])
    print(f'MANIFEST sha256:{man_sha}')
    print(f'TOTAL_COMPRESSED {total} = {total/1e9:.3f} GB')
    print(f'MAX_LAYER {max_layer} = {max_layer/1e9:.3f} GB')
    print(f'NEW_LAYERS_COMPRESSED {sum(l["size"] for l in new_layers)}')
    if total > 35_000_000_000:
        print('ERROR: total exceeds Salad 35 GB (compressed) cap',
              file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
