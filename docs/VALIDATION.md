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
cargo fmt --check                                              # Rust formatting
cargo clippy --all-targets -- -D warnings                      # Strict lints (clippy.toml + Cargo.toml)
cargo test --locked                                            # Rust unit and integration tests
cargo build --locked                                           # CLI for MCP and Blender checks
python3 tests/test_mcp_blender.py                              # stdio to Blender, GLB and sidecars
cargo build --release --locked                                 # CLI for the examples below
./target/release/arp-clone audit <rig.json>                    # Pure-Rust Rig Perfection Auditor (G1..G5/G6)
./target/release/arp-clone validate-glb <file.glb> --lampiao   # Pure-Rust structural GLB validator
blender --background --factory-startup \
  --python-exit-code 1 --python tests/test_blender_host.py     # Blender binding (CI uses 4.5)
blender --background --factory-startup \
  --python-exit-code 1 --python tests/test_spring_bake.py      # spring-bone bake
blender --background --factory-startup \
  --python-exit-code 1 --python tests/test_blocky_accessory.py # blocky_r15 + accessory merge
blender --background --factory-startup \
  --python-exit-code 1 --python tests/test_quadruped_host.py   # dog/horse four-leg IK/FK
python3 scripts/validate_glb.py --lampiao <file.glb>           # Python glTF structural validation
blender --background --factory-startup \
  --python scripts/benchmark_blender.py                        # bind/export timings
INPUT_GLB=/path/to/char.glb blender --background --factory-startup \
  --python scripts/evaluate_rig_perfection.py                  # 10-gate extreme-pose perfection evaluator
INPUT_GLB=/path/to/char.glb blender --background --factory-startup \
  --python scripts/test_30s_animation.py                       # 30s (900-frame) multi-stage animation benchmark
```

## Headless extension regression coverage

These tests cover extensions beyond SPEC §17, not additional engine-import
or visual-quality certifications.

| Area | Automated coverage | Remaining limitation |
|---|---|---|
| Animation audit | Malformed shapes/options, nonfinite/out-of-range samples, timestamp ordering, quaternion norms/sign equivalence, loop position/rotation and velocity seams | Sampled JSON channels only; GLB clips are checked and repaired by the GLB clip tools below |
| GLB clip tools | Clip contract (missing clips/joints, static rotations), seam spread over the window, closed loops byte-identical, too few window keys, samples shared with another clip refused, yaw zeroing of rotation and translation, corrupt accessor counts, wrong component types, CUBICSPLINE skipping | `LINEAR`/`STEP` float samplers only; `CUBICSPLINE` channels are reported and left alone, quantized or sparse accessors are refused |
| FABRIK | Curved and 32-segment chains, collinear starts, target at root, unreachable/already-solved targets, fixed root, segment lengths, determinism, invalid inputs | No joint limits, multiple effectors, or Blender IK integration |
| Surface-geodesic binding | Folded-U topology, independent components, isolated/zero-cost vertices, tied seeds, scale invariance, top-K normalization, malformed graphs/bones | Surface-edge graph only; real-asset deformation and large-mesh profiling remain external |
| CLI/MCP | All three tools discovered/called over stdio; stdout/file output; rejected requests; diagnostic reports and CLI failure exit codes | Clients must inspect `valid`, `converged`, and `unweighted_vertices` |
| Core robustness | Rig cycles, invalid unit scale/exact schema version, invalid/tiny/large weights, rotation/scale key retention, quintic foot-lock release and zero-blend behavior | Does not replace visual rig QA |

```bash
cargo test animation_
cargo test fabrik_
cargo test geodesic_
cargo test glb_anim
cargo test --test integration headless_features_
```

For manual CLI checks, create the input JSON files from the
[MCP guide examples](MCP.md#5-headless-geometry-and-animation-tools), then run:

```bash
./target/release/arp-clone audit-animation clip.json --out audit.json
./target/release/arp-clone fabrik chain.json --out solved-chain.json
./target/release/arp-clone bind-geodesic mesh.json --out weights.json
```

The local Blender 5.3 regression completed with 104 host checks, 16
spring-bake checks, and 16 blocky/accessory checks, with zero failures. Export logs still contain missing-animation-target warnings; the
passing structural tests do not establish visual animation parity.

## External checklist (per engine)

- [ ] Load `lampiao_gltf` GLB in lampiao (`src/anim.rs` evaluation vs. reference frames)
- [ ] Configure Unity Humanoid avatar from `unity_humanoid` GLB; check T-pose mapping
- [ ] Import UE5 FBX (`ue5_mannequin`); verify mannequin bone names + IK bones
- [ ] Import Godot humanoid GLB; verify `SkeletonProfileHumanoid` auto-mapping
- [ ] Load `vrm_humanoid` GLB in a VRM 1.0 viewer (VSeeFace / Three-VRM / UniVRM)
- [ ] Upload `mixamo` FBX to Mixamo; verify `mixamorig:*` auto-recognition & retargeting
