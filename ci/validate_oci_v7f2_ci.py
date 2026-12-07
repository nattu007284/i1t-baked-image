#!/usr/bin/env python3
"""V7F2 partial-bake variant of validate_oci_ci.py (plan A, 2026-12-07).

Same validator; only the EXPECTED set differs (8 V7F2 files).

Original docstring:
Structural + content validation of an assembled OCI layout.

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
    ("models-v7f2/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
     "opt/ComfyUI/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
    ("models-v7f2/vae/wan_2.1_vae.safetensors",
     "opt/ComfyUI/models/vae/wan_2.1_vae.safetensors"),
    ("models-v7f2/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
     "opt/ComfyUI/models/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"),
    ("models-v7f2/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
     "opt/ComfyUI/models/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"),
    ("models-v7f2/loras/Wan22-I2V-HIGH-Hip_Slammin_Assertive_Cowgirl.safetensors",
     "opt/ComfyUI/models/loras/Wan22-I2V-HIGH-Hip_Slammin_Assertive_Cowgirl.safetensors"),
    ("models-v7f2/loras/Wan22-I2V-LOW-Hip_Slammin_Assertive_Cowgirl.safetensors",
     "opt/ComfyUI/models/loras/Wan22-I2V-LOW-Hip_Slammin_Assertive_Cowgirl.safetensors"),
    ("models-v7f2/SEEDVR2/seedvr2_ema_3b_fp8_e4m3fn.safetensors",
     "opt/ComfyUI/models/SEEDVR2/seedvr2_ema_3b_fp8_e4m3fn.safetensors"),
    ("models-v7f2/SEEDVR2/ema_vae_fp16.safetensors",
     "opt/ComfyUI/models/SEEDVR2/ema_vae_fp16.safetensors"),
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
