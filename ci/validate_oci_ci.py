#!/usr/bin/env python3
"""Structural + content validation of an assembled OCI layout.

Checks (parameterized variant of validate_oci.py):
1. every blob's sha256 matches its filename;
2. config diff_ids count == manifest layers count;
3. each appended layer blob gunzips to a tar whose sha256 == its diff_id;
4. the appended layers together contain exactly the expected model
   files, in the Dockerfile COPY order, at the expected paths;
5. each extracted model file's sha256 equals the sha256 of the source
   file under <workdir>/models/... (content equivalence with the
   original image, independent of layer grouping).
"""
import argparse
import gzip
import hashlib
import json
import os
import sys
import tarfile

EXPECTED = [
    ("models/z_image_de_turbo_v1_bf16.safetensors",
     "opt/muse_models/z_image_de_turbo_v1_bf16.safetensors"),
    ("models/Z-Image-Turbo/model_index.json",
     "opt/muse_models/Z-Image-Turbo/model_index.json"),
    # Fix 2026-12-06 (I1T round 17): transformer config as the
    # extras-dir root config.json (must match assemble_oci_ci.py).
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


def sha256_stream(fobj):
    h = hashlib.sha256()
    while True:
        chunk = fobj.read(1 << 22)
        if not chunk:
            break
        h.update(chunk)
    return h.hexdigest()


def sha256_file(path):
    with open(path, 'rb') as f:
        return sha256_stream(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workdir', default='.')
    ap.add_argument('--layout', default='final-oci-ci')
    ap.add_argument('--base-layers', type=int, default=None,
                    help='number of base layers; default: read from '
                         '<workdir>/oci-base/manifest.json')
    args = ap.parse_args()
    workdir = os.path.abspath(args.workdir)
    layout = os.path.join(workdir, args.layout)
    blobs = os.path.join(layout, 'blobs', 'sha256')

    index = json.load(open(os.path.join(layout, 'index.json')))
    man_sha = index['manifests'][0]['digest'].split(':')[1]
    manifest = json.load(open(os.path.join(blobs, man_sha)))
    cfg_sha = manifest['config']['digest'].split(':')[1]
    config = json.load(open(os.path.join(blobs, cfg_sha)))
    layers = manifest['layers']
    diff_ids = config['rootfs']['diff_ids']
    print(f'layers={len(layers)} diff_ids={len(diff_ids)}')
    assert len(layers) == len(diff_ids), 'layer/diff_id count mismatch'

    n = 0
    for name in os.listdir(blobs):
        p = os.path.join(blobs, name)
        with open(p, 'rb') as f:
            actual = sha256_stream(f)
        assert actual == name, f'blob hash mismatch: {name}'
        n += 1
    print(f'blob integrity: {n} blobs OK')

    if args.base_layers is not None:
        base_count = args.base_layers
    else:
        base_man = json.load(open(os.path.join(
            workdir, 'oci-base', 'manifest.json')))
        base_count = len(base_man['layers'])
    appended = layers[base_count:]
    print(f'appended layers: {len(appended)}')

    # Walk appended layers in order; verify diff_id and collect files.
    found = []  # (path, sha256)
    for li, layer in enumerate(appended):
        sha = layer['digest'].split(':')[1]
        p = os.path.join(blobs, sha)
        h = hashlib.sha256()

        class Tee:
            def __init__(self, f):
                self.f = f

            def read(self, n=-1):
                data = self.f.read(n)
                h.update(data)
                return data

        with gzip.open(p, 'rb') as gz:
            tee = Tee(gz)
            tf = tarfile.open(fileobj=tee, mode='r|')
            for member in tf:
                if member.isfile():
                    fh = tf.extractfile(member)
                    found.append((member.name, sha256_stream(fh)))
            # tarfile in stream mode may stop before the trailing
            # zero/padding records; drain the stream so the diff_id
            # hash covers the complete uncompressed tar.
            while tee.read(1 << 22):
                pass
        actual_diff = h.hexdigest()
        want_diff = diff_ids[base_count + li].split(':')[1]
        assert actual_diff == want_diff, f'diff_id mismatch layer {li}'
        print(f'appended layer {li} OK (diff_id verified, '
              f'{layer["size"]/1e9:.3f} GB)')

    expected_paths = [d for _, d in EXPECTED]
    found_paths = [p for p, _ in found]
    assert found_paths == expected_paths, (
        f'path/order mismatch:\n found={found_paths}\n want={expected_paths}')
    print('paths + order: OK (matches Dockerfile COPY order)')

    for (src_rel, dest), (path, got_sha) in zip(EXPECTED, found):
        want_sha = sha256_file(os.path.join(workdir, src_rel))
        assert got_sha == want_sha, f'content mismatch: {dest}'
        print(f'content OK: {dest}')
    total = sum(l['size'] for l in layers)
    print(f'TOTAL_COMPRESSED {total} = {total/1e9:.3f} GB')
    print(f'MAX_LAYER {max(l["size"] for l in layers)/1e9:.3f} GB')
    print('ALL VALIDATION PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
