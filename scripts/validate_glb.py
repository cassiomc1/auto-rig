#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Structural glTF validator for exported character GLBs (stdlib only).

This is the in-repo half of validation experiment E-07 (docs/VALIDATION.md):
it checks everything that can be checked without the target engine —
GLB chunk structure, node/skin/accessor consistency, inverse-bind-matrix
counts, JOINTS/WEIGHTS attribute shapes and weight normalization, and
animation channel/sampler consistency (LINEAR interpolation required for
lampiao-profile files). Importing inside Unity/Unreal/Godot/DuMalEngine/
lampiao remains the external checklist.

Usage:
    python3 scripts/validate_glb.py [--lampiao] file.glb [file2.glb ...]

Exit code 0 when every file passes, 1 otherwise.
"""

import json
import struct
import sys


def _accessor_data(doc, bin_data, accessor):
    view = doc["bufferViews"][accessor["bufferView"]]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    comp = accessor["componentType"]
    type_count = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[accessor["type"]]
    fmt = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}[comp]
    size = struct.calcsize(fmt)
    stride = view.get("byteStride", size * type_count)
    values = []
    for i in range(accessor["count"]):
        start = offset + i * stride
        values.append(struct.unpack_from("<" + fmt * type_count, bin_data, start))
    return values, accessor.get("normalized", False)


def validate(path, require_linear=False):
    errors = []
    data = open(path, "rb").read()
    if len(data) < 20 or data[:4] != b"glTF":
        return [f"{path}: bad GLB magic"]
    version, total = struct.unpack_from("<II", data, 4)
    if version != 2:
        errors.append(f"{path}: GLB version {version} != 2")
    if total != len(data):
        errors.append(f"{path}: header length {total} != file size {len(data)}")
    json_len, json_type = struct.unpack_from("<I4s", data, 12)
    if json_type != b"JSON":
        errors.append(f"{path}: first chunk is not JSON")
        return errors
    try:
        doc = json.loads(data[20:20 + json_len])
    except Exception as exc:
        return [f"{path}: JSON chunk does not parse: {exc}"]
    bin_offset = 20 + json_len
    bin_data = b""
    if bin_offset + 8 <= len(data):
        bin_len, bin_type = struct.unpack_from("<I4s", data, bin_offset)
        if bin_type not in (b"BIN\x00", b"BIN"):
            errors.append(f"{path}: second chunk is not BIN")
        bin_data = data[bin_offset + 8:bin_offset + 8 + bin_len]

    nodes = doc.get("nodes", [])
    accessors = doc.get("accessors", [])
    for skin in doc.get("skins", []):
        joints = skin.get("joints", [])
        for joint in joints:
            if not (0 <= joint < len(nodes)):
                errors.append(f"{path}: skin joint index {joint} out of range")
        ibm = skin.get("inverseBindMatrices")
        if ibm is not None:
            if not (0 <= ibm < len(accessors)):
                errors.append(f"{path}: inverseBindMatrices accessor out of range")
            elif accessors[ibm]["count"] != len(joints):
                errors.append(f"{path}: inverseBindMatrices count != joint count")

    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos_count = accessors[attrs["POSITION"]]["count"]
            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                joints_acc = accessors[attrs["JOINTS_0"]]
                weights_acc = accessors[attrs["WEIGHTS_0"]]
                if joints_acc["count"] != pos_count or weights_acc["count"] != pos_count:
                    errors.append(f"{path}: JOINTS/WEIGHTS count != POSITION count")
                if joints_acc["type"] != "VEC4" or weights_acc["type"] != "VEC4":
                    errors.append(f"{path}: JOINTS_0/WEIGHTS_0 must be VEC4")
                weights, normalized = _accessor_data(doc, bin_data, weights_acc)
                bad = 0
                for w in weights:
                    if normalized:
                        total_w = sum(v / 255.0 for v in w)
                    else:
                        total_w = sum(w)
                    if not (0.99 <= total_w <= 1.01) and total_w > 0.0:
                        bad += 1
                if bad:
                    errors.append(f"{path}: {bad} vertices have non-normalized weights")

    for anim in doc.get("animations", []):
        samplers = anim.get("samplers", [])
        for channel in anim.get("channels", []):
            sampler_idx = channel.get("sampler", -1)
            if not (0 <= sampler_idx < len(samplers)):
                errors.append(f"{path}: animation channel sampler index out of range")
                continue
            node_idx = channel.get("target", {}).get("node", -1)
            if not (0 <= node_idx < len(nodes)):
                errors.append(f"{path}: animation channel node index out of range")
            interpolation = samplers[sampler_idx].get("interpolation", "LINEAR")
            if require_linear and interpolation != "LINEAR":
                errors.append(f"{path}: animation interpolation {interpolation} != LINEAR (lampiao)")
            inputs = accessors[samplers[sampler_idx]["input"]]["count"]
            outputs = accessors[samplers[sampler_idx]["output"]]["count"]
            if channel.get("target", {}).get("path") == "weights":
                # Morph weights: outputs = inputs * morph-target count.
                if inputs == 0 or outputs % inputs != 0:
                    errors.append(f"{path}: animation weights sampler count mismatch")
            elif inputs != outputs:
                errors.append(f"{path}: animation sampler input/output count mismatch")
    return errors


def main(argv):
    require_linear = "--lampiao" in argv
    paths = [a for a in argv if a != "--lampiao"]
    if not paths:
        print(__doc__)
        return 2
    failed = 0
    for path in paths:
        errors = validate(path, require_linear=require_linear)
        if errors:
            failed += 1
            for error in errors:
                print(f"FAIL {error}")
        else:
            print(f"PASS {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
