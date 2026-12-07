# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Acessórios com esqueleto próprio (cabelo/rabo de cavalo do Sketchfab presos a um osso do personagem).

Um acessório importado costuma trazer a própria armature (ex.: 17 ossos de um rabo de cavalo) presa por parentesco
à cabeça do personagem. Esse esqueleto aninhado quebra exportadores glTF (o acessório sai na origem ou some) e deixa
o cabelo rígido. Duas saídas:

* `rigidify_accessory`: congela a forma atual do acessório, prende a malha ao osso/objeto onde a armature estava
  presa e apaga a armature (barato; cabelo rígido, sem esqueleto aninhado);
* `merge_accessory`: funde os ossos do acessório no esqueleto do personagem, filhos do osso de destino (ex.: cabeca),
  com os grupos de vértices renomeados — um só esqueleto, que exporta certo — e marca as cadeias para
  `bake_spring`, que grava um balanço de mola (o cabelo atrasa e balança quando a cabeça mexe).
"""
import json

import bpy
from mathutils import Matrix, Vector


def _arm_of_mesh(mesh):
    return next((m.object for m in mesh.modifiers if m.type == "ARMATURE" and m.object), None)


def nested_accessory_armatures(char_arm):
    """Armatures presas (direta ou indiretamente, por objeto ou osso) ao `char_arm`."""
    out = []
    for o in bpy.data.objects:
        if o.type != "ARMATURE" or o == char_arm:
            continue
        p = o.parent
        while p is not None:
            if p == char_arm:
                out.append(o)
                break
            p = p.parent
    return out


def skinned_meshes(acc_arm):
    return [o for o in bpy.data.objects if o.type == "MESH" and _arm_of_mesh(o) == acc_arm]


def _set_world(ob, mw):
    ob.matrix_world = mw


def rigidify_accessory(acc_arm):
    """Congela as malhas do acessório na pose atual, prende-as ao pai da armature e apaga a armature.
    Devolve as malhas."""
    dg = bpy.context.evaluated_depsgraph_get()
    malhas = skinned_meshes(acc_arm)
    pai, tipo, osso = acc_arm.parent, acc_arm.parent_type, acc_arm.parent_bone
    for m in malhas:
        ev = m.evaluated_get(dg)
        novo = bpy.data.meshes.new_from_object(ev, depsgraph=dg)
        mw = m.matrix_world.copy()
        for md in [md for md in m.modifiers if md.type == "ARMATURE"]:
            m.modifiers.remove(md)
        velho = m.data
        m.data = novo
        if velho.users == 0:
            bpy.data.meshes.remove(velho)
        m.vertex_groups.clear()
        m.parent = pai
        if pai is not None:
            m.parent_type = tipo if tipo == "BONE" else "OBJECT"
            if tipo == "BONE":
                m.parent_bone = osso
        bpy.context.view_layer.update()
        _set_world(m, mw)
    bpy.data.objects.remove(acc_arm)
    return malhas


def _apply_pose_as_rest(arm, malhas):
    """A pose em que o acessório aparece vira o repouso (GLB do Sketchfab costuma trazer repouso diferente da pose
    exibida): aplica o modificador Armature nas malhas (forma atual), aplica a pose como repouso e religa."""
    dg = bpy.context.evaluated_depsgraph_get()
    for m in malhas:
        ev = m.evaluated_get(dg)
        novo = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
        velho = m.data
        m.data = novo
        if velho.users == 0:
            bpy.data.meshes.remove(velho)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    arm.select_set(False)


def merge_accessory(acc_arm, char_arm, bone: str = None, prefix: str = None, spring: dict = None):
    """Funde os ossos de `acc_arm` em `char_arm` como filhos de `bone` (padrão: o osso em que a armature estava presa).
    Renomeia os ossos com `prefix` (padrão: nome da armature + '_') e os grupos de vértices das malhas. `spring`
    (dict com stiffness, damping, gravity) é gravado em cada osso como `arpc_spring`. Devolve os nomes dos ossos."""
    bone = bone or (acc_arm.parent_bone if acc_arm.parent_type == "BONE" else None)
    if not bone or bone not in char_arm.data.bones:
        raise ValueError(f"osso de destino inválido: {bone!r}")
    prefix = prefix if prefix is not None else "".join(c if c.isalnum() else "_" for c in acc_arm.name) + "_"
    malhas = skinned_meshes(acc_arm)
    nomes = {b.name: prefix + b.name for b in acc_arm.data.bones}
    for m in malhas:
        for vg in m.vertex_groups:
            if vg.name in nomes:
                vg.name = nomes[vg.name]
    for b in acc_arm.data.bones:
        b.name = nomes[b.name]
    raizes = [prefix + b.name[len(prefix):] for b in acc_arm.data.bones if b.parent is None]
    mws = {m: m.matrix_world.copy() for m in malhas}
    acc_arm.animation_data_clear()
    _apply_pose_as_rest(acc_arm, malhas)
    bpy.ops.object.mode_set(mode="OBJECT") if bpy.context.mode != "OBJECT" else None
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.update()
    mw_acc = acc_arm.matrix_world.copy()
    acc_arm.parent = None               # a junção usa a posição no mundo; o parentesco vira o osso
    acc_arm.matrix_world = mw_acc
    acc_arm.select_set(True)
    char_arm.select_set(True)
    bpy.context.view_layer.objects.active = char_arm
    bpy.ops.object.join()
    bpy.ops.object.mode_set(mode="EDIT")
    eb = char_arm.data.edit_bones
    for r in raizes:
        eb[r].parent = eb[bone]
        eb[r].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    for m in malhas:
        for md in m.modifiers:
            if md.type == "ARMATURE":
                md.object = char_arm
        m.parent = char_arm
        m.parent_type = "OBJECT"
        bpy.context.view_layer.update()
        m.matrix_world = mws[m]
    novos = list(nomes.values())
    for n in novos:
        pb = char_arm.pose.bones[n]
        pb.rotation_mode = "QUATERNION"
        if spring is not None:
            pb["arpc_spring"] = json.dumps(spring)
    return novos


def spring_chains(arm):
    """Cadeias marcadas com `arpc_spring` (raiz → ponta), na ordem da hierarquia."""
    marcados = {pb.name for pb in arm.pose.bones if "arpc_spring" in pb}
    cadeias = []
    for pb in arm.pose.bones:
        if pb.name in marcados and (pb.parent is None or pb.parent.name not in marcados):
            cadeia, cur = [], pb
            while cur is not None and cur.name in marcados:
                cadeia.append(cur.name)
                filhos = [c for c in cur.children if c.name in marcados]
                cur = filhos[0] if filhos else None
            cadeias.append(cadeia)
    return cadeias


def bake_spring(arm, frame_start: int, frame_end: int, stiffness: float = None, damping: float = None,
                gravity: float = None) -> int:
    """Grava balanço de mola nas cadeias `arpc_spring`: a ponta de cada osso persegue a posição de repouso (presa ao
    pai já posto), com rigidez/amortecimento; o osso gira para apontar para ela. Roda depois da animação do corpo.
    Devolve o nº de ossos gravados."""
    cadeias = spring_chains(arm)
    if not cadeias:
        return 0
    scene = bpy.context.scene
    mw = arm.matrix_world
    st = {}
    for cadeia in cadeias:
        for n in cadeia:
            cfg = json.loads(arm.pose.bones[n]["arpc_spring"])
            st[n] = dict(k=stiffness if stiffness is not None else cfg.get("stiffness", 0.25),
                         d=damping if damping is not None else cfg.get("damping", 0.75),
                         g=gravity if gravity is not None else cfg.get("gravity", 0.0), pos=None, vel=Vector())
            pb = arm.pose.bones[n]
            pb.matrix_basis = Matrix.Identity(4)
    total = 0
    for frame in range(int(frame_start), int(frame_end) + 1):
        scene.frame_set(frame)
        for cadeia in cadeias:
            for n in cadeia:
                pb = arm.pose.bones[n]
                pb.matrix_basis = Matrix.Identity(4)
                bpy.context.view_layer.update()
                alvo = mw @ pb.tail          # ponta em repouso, presa ao pai já posto
                cab = mw @ pb.head
                s = st[n]
                if s["pos"] is None:
                    s["pos"] = alvo.copy()
                acc = (alvo - s["pos"]) * s["k"] + Vector((0, 0, -s["g"] * 0.01))
                s["vel"] = (s["vel"] + acc) * s["d"]
                s["pos"] = s["pos"] + s["vel"]
                comp = (alvo - cab).length
                s["pos"] = cab + (s["pos"] - cab).normalized() * comp   # comprimento do osso fixo
                inv = mw.inverted()
                q = (inv.to_3x3() @ (alvo - cab)).normalized().rotation_difference((inv.to_3x3() @ (s["pos"] - cab)).normalized())
                m = pb.matrix.copy()
                rot = q.to_matrix().to_4x4() @ Matrix.Translation(-m.to_translation())
                pb.matrix = Matrix.Translation(m.to_translation()) @ rot @ m
                bpy.context.view_layer.update()
                pb.keyframe_insert("rotation_quaternion", frame=frame)
                total += 1
    return total // max(1, int(frame_end) - int(frame_start) + 1)
