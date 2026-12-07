# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Teste headless do preset blocky_r15 (retarget por direção) e dos acessórios com esqueleto próprio.

Run: blender --background --factory-startup --python tests/test_blocky_accessory.py

Sem assets externos: monta um alvo estilo Mixamo (braços em T, frente +X), anima o blocky_r15 e confere a direção
dos ossos no alvo; monta um personagem com um "rabo de cavalo" de esqueleto próprio (repouso diferente da pose,
como os GLB do Sketchfab), funde/achata e confere que a malha não sai do lugar e que a mola atrasa a ponta.
"""
import math
import os
import sys

import bpy
from mathutils import Euler, Matrix, Vector

FAILURES = []


def check(condition, message):
    print(f"[{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        FAILURES.append(message)


def _arm(nome, ossos, loc=(0, 0, 0)):
    ad = bpy.data.armatures.new(nome)
    arm = bpy.data.objects.new(nome, ad)
    bpy.context.scene.collection.objects.link(arm)
    arm.location = loc
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = {}
    for n, h, t, p in ossos:
        b = ad.edit_bones.new(n)
        b.head, b.tail = h, t
        if p:
            b.parent = eb[p]
        eb[n] = b
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def _mixamo():
    """Alvo Mixamo mínimo: frente +X, esquerda +Y, braços em T."""
    ns = "mixamorig:"
    return _arm("alvo", [
        (ns + "Hips", (0, 0, 0.5), (0, 0, 0.56), None),
        (ns + "Spine", (0, 0, 0.56), (0, 0, 0.7), ns + "Hips"),
        (ns + "Head", (0, 0, 0.8), (0, 0, 0.9), ns + "Spine"),
        (ns + "LeftArm", (0, 0.1, 0.74), (0, 0.25, 0.74), ns + "Spine"),
        (ns + "LeftForeArm", (0, 0.25, 0.74), (0, 0.39, 0.74), ns + "LeftArm"),
        (ns + "RightArm", (0, -0.1, 0.74), (0, -0.25, 0.74), ns + "Spine"),
        (ns + "RightForeArm", (0, -0.25, 0.74), (0, -0.39, 0.74), ns + "RightArm"),
        (ns + "LeftUpLeg", (0, 0.06, 0.47), (0, 0.06, 0.27), ns + "Hips"),
        (ns + "LeftLeg", (0, 0.06, 0.27), (0, 0.06, 0.09), ns + "LeftUpLeg"),
        (ns + "LeftFoot", (0, 0.06, 0.09), (0.06, 0.06, 0.02), ns + "LeftLeg"),
        (ns + "LeftToeBase", (0.06, 0.06, 0.02), (0.1, 0.06, 0.02), ns + "LeftFoot"),
        (ns + "RightUpLeg", (0, -0.06, 0.47), (0, -0.06, 0.27), ns + "Hips"),
        (ns + "RightLeg", (0, -0.06, 0.27), (0, -0.06, 0.09), ns + "RightUpLeg"),
    ])


def _dir(arm, nome):
    pb = arm.pose.bones[nome]
    return (pb.tail - pb.head).normalized()


def teste_retarget(RO):
    src = RO.build_blocky_r15("fonte")
    check(len(src.data.bones) == 16 and src.get("arpc_preset") == "blocky_r15", "blocky_r15: 12 ossos + 4 alvos de IK")
    alvo = _mixamo()
    # quadro 1: repouso (braços para baixo); quadro 2: braço esquerdo levantado para a frente (−Y no avatar)
    pb = src.pose.bones["braco_sup.L"]
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = (1, 0, 0, 0)
    pb.keyframe_insert("rotation_quaternion", frame=1)
    pb.rotation_quaternion = Euler((math.radians(-90), 0, 0)).to_quaternion()   # aponta para −Y (frente)
    pb.keyframe_insert("rotation_quaternion", frame=2)
    n = RO.retarget_bake(src, alvo, 1, 2)
    check(n == 11, f"retarget: 11 ossos mapeados ({n})")
    cena = bpy.context.scene
    cena.frame_set(1)
    d1 = _dir(alvo, "mixamorig:LeftArm")
    check(d1.z < -0.95, f"repouso do avatar (braço para baixo) vira braço para baixo no alvo em T ({d1})")
    cena.frame_set(2)
    d2 = _dir(alvo, "mixamorig:LeftArm")
    check(d2.x > 0.95, f"braço à frente do avatar (−Y) vira frente do alvo (+X) ({d2})")
    dperna = _dir(alvo, "mixamorig:LeftUpLeg")
    check(dperna.z < -0.95, f"perna segue o repouso ({dperna})")


def _personagem_com_rabo():
    corpo = _arm("corpo", [("tronco", (0, 0, 0), (0, 0, 1), None), ("cabeca", (0, 0, 1), (0, 0, 1.4), "tronco")])
    rabo = _arm("rabo", [("r1", (0, 0, 0), (0, 0, -0.2), None), ("r2", (0, 0, -0.2), (0, 0, -0.4), "r1")])
    rabo.parent, rabo.parent_type, rabo.parent_bone = corpo, "BONE", "cabeca"
    bpy.context.view_layer.update()
    rabo.matrix_world = Matrix.Translation((0, 0.15, 1.3))
    # pose exibida diferente do repouso (como os GLB do Sketchfab)
    rabo.pose.bones["r1"].rotation_mode = "XYZ"
    rabo.pose.bones["r1"].rotation_euler = (math.radians(30), 0, 0)
    bpy.ops.mesh.primitive_cube_add(size=0.1, location=(0, 0.15, 1.0))
    m = bpy.context.object
    m.name = "rabo_malha"
    m.parent = rabo
    bpy.context.view_layer.update()
    m.matrix_world = Matrix.Translation((0, 0.15, 1.0))
    md = m.modifiers.new("Armature", "ARMATURE")
    md.object = rabo
    vg = m.vertex_groups.new(name="r2")
    vg.add(range(len(m.data.vertices)), 1.0, "REPLACE")
    bpy.context.view_layer.update()
    return corpo, rabo, m


def _verts_mundo(m):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = m.evaluated_get(dg)
    me = ev.to_mesh()
    pts = [ev.matrix_world @ v.co for v in me.vertices]
    ev.to_mesh_clear()
    return pts


def _desvio(a, b):
    return max((x - y).length for x, y in zip(a, b))


def teste_acessorio(AO, modo):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    corpo, rabo, m = _personagem_com_rabo()
    check(AO.nested_accessory_armatures(corpo) == [rabo], f"{modo}: acha a armature aninhada")
    antes = _verts_mundo(m)
    if modo == "rigido":
        AO.rigidify_accessory(rabo)
    else:
        nomes = AO.merge_accessory(rabo, corpo, bone="cabeca", spring=dict(stiffness=0.2, damping=0.7))
        check(len(nomes) == 2 and all(n in corpo.data.bones for n in nomes), f"{modo}: ossos fundidos no corpo")
        check(corpo.data.bones[nomes[0]].parent.name == "cabeca", f"{modo}: raiz do rabo filha de cabeca")
    bpy.context.view_layer.update()
    check(not AO.nested_accessory_armatures(corpo), f"{modo}: sem esqueleto aninhado")
    dv = _desvio(antes, _verts_mundo(m))
    check(dv < 1e-4, f"{modo}: malha não sai do lugar (desvio {dv:.2e})")
    # a cabeça gira: o rabo acompanha (e, fundido com mola, a ponta atrasa)
    cab = corpo.pose.bones["cabeca"]
    cab.rotation_mode = "XYZ"
    cab.rotation_euler = (0, 0, 0)
    cab.keyframe_insert("rotation_euler", frame=1)
    cab.rotation_euler = (0, 0, math.radians(60))
    cab.keyframe_insert("rotation_euler", frame=4)
    if modo == "fundido":
        AO.bake_spring(corpo, 1, 12)
        cena = bpy.context.scene
        cena.frame_set(4)
        ponta = corpo.pose.bones[nomes[-1]]
        alvo_sem_mola = corpo.pose.bones["cabeca"].matrix @ corpo.data.bones["cabeca"].matrix_local.inverted() @ \
            corpo.data.bones[nomes[-1]].tail_local
        atraso = (ponta.tail - alvo_sem_mola).length
        check(atraso > 0.005, f"fundido: a mola atrasa a ponta quando a cabeça gira ({atraso:.3f} m)")
        cena.frame_set(12)
        ponta = corpo.pose.bones[nomes[-1]]
        alvo_sem_mola = corpo.pose.bones["cabeca"].matrix @ corpo.data.bones["cabeca"].matrix_local.inverted() @ \
            corpo.data.bones[nomes[-1]].tail_local
        check((ponta.tail - alvo_sem_mola).length < atraso, "fundido: a mola assenta depois que a cabeça para")
    else:
        bpy.context.scene.frame_set(4)
        depois = _verts_mundo(m)
        check(_desvio(antes, depois) > 0.05, "rígido: o rabo acompanha a cabeça")


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(repo_root, "blender"))
    from arp_host import accessory_ops as AO
    from arp_host import retarget_ops as RO
    bpy.ops.wm.read_factory_settings(use_empty=True)
    teste_retarget(RO)
    teste_acessorio(AO, "rigido")
    teste_acessorio(AO, "fundido")
    print(f"\n{len(FAILURES)} falha(s)" if FAILURES else "\nOK")
    sys.exit(1 if FAILURES else 0)


main()
