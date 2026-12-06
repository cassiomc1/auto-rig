# Experimental validation plan (SPEC §17) — status

Clean-room rule: validation observes only public behavior (official docs,
public bone lists, engine documentation). Items marked **external** require
the respective engine/host binary and a human/CI run with that engine
installed; they cannot be completed from this repository alone.

| ID | Experiment | Status |
|---|---|---|
| E-01 | Bone inventory per preset (Human/Dog/Horse/Bird) | Human: documented [D]/[O], implemented. Dog/Horse/Bird names inferred [I] upstream [NC] — **external**: confirm against public ARP preset listings when available |
| E-02 | Marker solver accuracy | **Automated:** Rust precision test drives every major human joint + explicit dog endpoints to exact marker positions (`smart::tests::solve_precision_all_major_joints`); Blender snap/Go verified headlessly. Multi-character <2 cm study: **external** |
| E-03 | Heat vs Voxel skinning quality | **Automated (partial):** heat bind + voxel transfer verified on procedural characters; visual quality comparison is **external** |
| E-04 | Pole angle calibration | **Automated:** geometric search implemented; bend-direction asserted via IK tests |
| E-05 | Snap precision (FK↔IK) | **Automated (partial):** IK/FK switch moves deform bones exactly to targets in tests; <1 mm snap study **external** |
| E-06 | Rest pose handling in retarget | **Automated:** world-delta retarget identity/translation cases unit-tested; live Remap bake verified in Blender |
| E-07 | Engine imports (Unity/UE/Godot) | **Automated (structural):** `scripts/validate_glb.py` validates chunk structure, skins, weights normalization, and animation samplers (LINEAR for lampiao) on all exported artifacts. Import inside each engine: **external checklist below** |
| E-08 | Performance (bind/export time on large meshes) | **Automated harness:** `scripts/benchmark_blender.py` times bind/export vs. resolution (e.g. 1120 verts: bind 0.07 s, export 0.07 s). Large-mesh (100k+) profiling: **external** |
| E-09 | Facial rig completeness | **Automated (partial):** bone derivation, shape keys, blink, auto-eyelids, correctives verified; visual facial QA **external** |
| E-10 | Quick Rig on real skeletons (Mixamo/CC4/UE5) | **Automated (partial):** name conversion + preserve/convert verified on synthetic rigs; third-party skeleton fixtures are **external** |
| E-11 | Bendy/Spline behavior in export | **Automated (partial):** B-Bone segments/tangent + Spline IK realized; export visual parity **external** |
| E-12 | Asymmetric characters (Smart mirror off) | **Automated (partial):** solver works without mirroring; asymmetric fixture study **external** |
| E-13 | Action slots / multi-action export | **Automated (partial):** bake produces per-action GLB animations; slot-based action management is host-version dependent |

## How to run the automated parts

```bash
cargo test                                                     # Rust core (72 tests)
blender --background --factory-startup \
  --python tests/test_blender_host.py                          # Blender binding (92 checks)
python3 scripts/validate_glb.py --lampiao <file.glb>           # glTF structural validation
blender --background --factory-startup \
  --python scripts/benchmark_blender.py                        # bind/export timings
```

## External checklist (per engine)

- [ ] Import `dumal_gltf` GLB in DuMalEngine Studio + runtime; play baked clip
- [ ] Load `lampiao_gltf` GLB in lampiao (`src/anim.rs` evaluation vs. reference frames)
- [ ] Configure Unity Humanoid avatar from `unity_humanoid` GLB; check T-pose mapping
- [ ] Import UE5 FBX (`ue5_mannequin`); verify mannequin bone names + IK bones
- [ ] Import Godot humanoid GLB; verify `SkeletonProfileHumanoid` auto-mapping
