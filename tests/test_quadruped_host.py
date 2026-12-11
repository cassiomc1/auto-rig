# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Headless acceptance test for quadruped rigs in the Blender host binding.

Run: blender --background --factory-startup --python-exit-code 1 --python tests/test_quadruped_host.py

For the dog and horse presets: Match to Rig must give each of the four legs an IK chain (target, pole, Soft IK
helper) beside its FK chain, drive the root deform from c_root.x, switch the deform legs between FK and IK, and
bend each leg the right way when its IK foot is lifted: the front elbow goes back (+Y), the hind stifle goes
forward (-Y).
"""

import os
import sys

import bpy
from mathutils import Vector

FAILURES = []


def check(condition, message):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {message}")
    if not condition:
        FAILURES.append(message)


LEGS = (
    # label, upper, lower, foot, toes, sign of the expected joint shift along Y when the foot is lifted
    ("front", "front_arm", "front_forearm", "front_foot", "front_toes", 1.0),
    ("hind", "hind_thigh", "hind_leg", "hind_foot", "hind_toes", -1.0),
)


def world_head(arm, name):
    bpy.context.view_layer.update()
    return (arm.matrix_world @ arm.pose.bones[name].head).copy()


def world_tail(arm, name):
    bpy.context.view_layer.update()
    return (arm.matrix_world @ arm.pose.bones[name].tail).copy()


def check_preset(build, preset):
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    arm = build.create_reference_armature(preset, f"{preset}1")
    check(arm is not None, f"{preset}: reference armature created")
    build.match_to_rig(arm)
    pose = arm.pose.bones
    names = set(arm.data.bones.keys())

    # Root deform follows c_root.x (there is no c_root_master.x on a quadruped).
    root_cons = [c for c in pose["root.x"].constraints if c.type == "COPY_TRANSFORMS"]
    check(any(c.subtarget == "c_root.x" for c in root_cons), f"{preset}: root.x copies c_root.x")
    before = world_head(arm, "root.x")
    pose["c_root.x"].location = Vector((0.0, 0.1, 0.0))
    moved = (world_head(arm, "root.x") - before).length
    check(moved > 0.05, f"{preset}: moving c_root.x moves the root deform ({moved:.3f} m)")
    pose["c_root.x"].location = Vector((0.0, 0.0, 0.0))

    for label, upper, lower, foot, toes, bend_sign in LEGS:
        for side in ("l", "r"):
            s = f".{side}"
            ik_root, ik_lower = f"c_{upper}_ik{s}", f"c_{lower}_ik{s}"
            target, pole = f"c_{foot}_ik{s}", f"c_{label}_leg_pole{s}"
            soft = f"mch_{foot}_soft{s}"
            for bone in (ik_root, ik_lower, target, pole, f"c_{toes}_ik{s}", soft, f"c_{upper}{s}"):
                check(bone in names, f"{preset}: bone '{bone}' exists")
            if not all(b in names for b in (ik_root, ik_lower, target, pole, soft)):
                continue
            iks = [c for c in pose[ik_lower].constraints if c.type == "IK"]
            check(
                len(iks) == 1 and iks[0].subtarget == soft and iks[0].pole_subtarget == pole
                and iks[0].chain_count == 2,
                f"{preset}: 2-bone IK on {ik_lower} to {soft} with pole {pole}",
            )
            check("arp_ik_fk" in pose[ik_root], f"{preset}: IK/FK switch on {ik_root}")
            deform_foot = f"{foot}{s}"
            cons = [c.subtarget for c in pose[deform_foot].constraints if c.type == "COPY_TRANSFORMS"]
            check(f"c_{foot}{s}" in cons and soft in cons, f"{preset}: {deform_foot} copies FK and IK ({cons})")

            # FK: rotating the upper FK control moves the deform paw.
            rest = world_head(arm, deform_foot)
            pose[f"c_{upper}{s}"].rotation_mode = "XYZ"
            pose[f"c_{upper}{s}"].rotation_euler = (0.5, 0.0, 0.0)
            fk_moved = (world_head(arm, deform_foot) - rest).length
            check(fk_moved > 0.02, f"{preset}: FK moves {deform_foot} ({fk_moved:.3f} m)")
            pose[f"c_{upper}{s}"].rotation_euler = (0.0, 0.0, 0.0)

            # IK: lift the foot target; the paw follows, the toes follow, and the middle joint bends the right way.
            pose[ik_root]["arp_ik_fk"] = 1.0
            knee_rest = world_tail(arm, f"{upper}{s}")
            toes_rest = world_head(arm, f"{toes}{s}")
            lift = arm.data.bones[ik_root].length * 0.5
            pose[target].location = Vector((0.0, 0.0, 0.0))
            # Move the target up in armature space (+Z), whatever its bone orientation.
            mat = arm.data.bones[target].matrix_local.to_3x3().inverted()
            pose[target].location = mat @ Vector((0.0, 0.0, lift))
            paw = world_head(arm, deform_foot)
            check(paw.z - rest.z > lift * 0.6, f"{preset}: IK lifts {deform_foot} ({paw.z - rest.z:.3f} of {lift:.3f})")
            toes_up = world_head(arm, f"{toes}{s}").z - toes_rest.z
            check(toes_up > lift * 0.6, f"{preset}: {toes}{s} follows the IK foot ({toes_up:.3f})")
            knee = world_tail(arm, f"{upper}{s}")
            shift = (knee.y - knee_rest.y) * bend_sign
            check(shift > 0.0, f"{preset}: {label} {side} joint bends the right way (dy={knee.y - knee_rest.y:+.3f})")
            pose[target].location = Vector((0.0, 0.0, 0.0))
            pose[ik_root]["arp_ik_fk"] = 0.0
            bpy.context.view_layer.update()


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(repo_root, "blender"))
    import arp_host
    from arp_host import build

    arp_host.register()
    for preset in ("dog", "horse"):
        check_preset(build, preset)
    print(f"\n{len(FAILURES)} failure(s)")
    if FAILURES:
        raise SystemExit(1)


main()
