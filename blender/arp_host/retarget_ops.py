# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Preset `blocky_r15` e retarget por direção (proporções diferentes).

O esqueleto `blocky_r15` é o do avatar_fino da Nellinha Blox: 12 ossos R15-like, roll 0, frente para -Y, lado L em +X
(`data/remap_blocky_r15.json`). Dois usos:

* `build_blocky_r15()` cria esse esqueleto (com IK de pernas desligado por padrão) para um personagem novo;
* `retarget_bake()` leva o movimento de um esqueleto `blocky_r15` animado (as 20 ações do elenco) para um esqueleto
  Mixamo (personagens do Tripo), osso a osso, pela DIREÇÃO de cada osso no mundo, não pela posição: braços em T no
  repouso do Mixamo e braços para baixo no repouso do avatar não importam, e as proporções do alvo são mantidas.

Diferente de `build.remap_bake` (delta de matriz no mundo, que supõe o mesmo repouso e copia posições), aqui só a
rotação vai para o alvo; a raiz recebe o deslocamento do quadril escalado pela altura.
"""
import json
import os

import bpy
from mathutils import Matrix, Vector

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_remap(preset: str = "blocky_r15") -> dict:
    with open(os.path.join(DATA, f"remap_{preset}.json"), encoding="utf-8") as fh:
        return json.load(fh)


def resolve_bone(arm, short: str):
    """Nome real do osso no alvo, tolerando namespaces (`mixamorig:Hips`, `Armature|Hips`)."""
    for b in arm.data.bones:
        if b.name == short or b.name.rsplit(":", 1)[-1] == short or b.name.rsplit("|", 1)[-1] == short:
            return b.name
    return None


def build_blocky_r15(name: str = "blocky_r15", height: float = None, collection=None, leg_ik: bool = True):
    """Cria o esqueleto `blocky_r15` (pés em z=0, frente -Y). `height` escala a partir de 1,86 m. Com `leg_ik`, cria
    os alvos ik_pe.* / ik_joelho.* e restrições IK nas canelas com influência 0 (ligue em `arm['ik_pernas']`)."""
    d = load_remap("blocky_r15")
    k = (height or d["altura"]) / d["altura"]
    ad = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, ad)
    (collection or bpy.context.scene.collection).objects.link(arm)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = {}
    for nome, head, tail, pai in d["skeleton"]:
        b = ad.edit_bones.new(nome)
        b.head, b.tail, b.roll = Vector(head) * k, Vector(tail) * k, 0.0
        if pai:
            b.parent = eb[pai]
        eb[nome] = b
    if leg_ik:
        for ik in d["leg_ik"]:
            canela = eb[ik["bone"]]
            pe = ad.edit_bones.new(ik["target"])
            pe.head, pe.tail = canela.tail, canela.tail + Vector((0, -0.12 * k, 0))
            pe.use_deform = False
            joelho = ad.edit_bones.new(ik["pole"])
            joelho.head = canela.head + Vector((0, -0.5 * k, 0))
            joelho.tail = joelho.head + Vector((0, -0.1 * k, 0))
            joelho.use_deform = False
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    arm["arpc_preset"] = "blocky_r15"
    if leg_ik:
        arm["ik_pernas"] = 0.0
        for ik in d["leg_ik"]:
            c = arm.pose.bones[ik["bone"]].constraints.new("IK")
            c.target, c.subtarget = arm, ik["target"]
            c.pole_target, c.pole_subtarget = arm, ik["pole"]
            c.pole_angle = -1.5708
            c.chain_count = ik["chain"]
            c.influence = 0.0
            fc = c.driver_add("influence")
            var = fc.driver.variables.new()
            var.name, var.type = "ik", "SINGLE_PROP"
            var.targets[0].id = arm
            var.targets[0].data_path = '["ik_pernas"]'
            fc.driver.expression = "ik"
    return arm


def _target_frame(arm) -> Matrix:
    """Base [esquerda, frente, cima] do alvo no espaço da armature, a partir das pernas e dos pés."""
    bones = arm.data.bones
    lu, ru = resolve_bone(arm, "LeftUpLeg"), resolve_bone(arm, "RightUpLeg")
    up = Vector((0, 0, 1))
    left = (bones[lu].head_local - bones[ru].head_local) if lu and ru else Vector((1, 0, 0))
    left = (left - up * left.dot(up)).normalized()
    forward = left.cross(up)
    lf, lt = resolve_bone(arm, "LeftFoot"), resolve_bone(arm, "LeftToeBase")
    if lf and lt:   # sentido da frente pelos dedos (o cruzamento acima pode sair invertido)
        toe = bones[lt].head_local - bones[lf].head_local
        if toe.dot(forward) < 0:
            forward, left = -forward, -left
    return Matrix((left, forward, up)).transposed()   # colunas = eixos


def _source_frame(d: dict) -> Matrix:
    f = d["source_facing"]
    return Matrix((Vector(f["left"]), Vector(f["forward"]), Vector(f["up"]))).transposed()


def _depth(bone) -> int:
    n = 0
    while bone.parent:
        bone, n = bone.parent, n + 1
    return n


def retarget_bake(source_arm, target_arm, frame_start: int, frame_end: int, preset: str = "blocky_r15",
                  step: int = 1) -> int:
    """Grava no alvo (Mixamo) o movimento do `source_arm` (blocky_r15) quadro a quadro. Devolve o nº de ossos
    mapeados. As actions anteriores do alvo são desligadas (não apagadas)."""
    d = load_remap(preset)
    F = (_target_frame(target_arm) @ _source_frame(d).inverted()).to_quaternion()
    Fi = F.inverted()
    pares = []
    for s, t in d["map"].items():
        tn = resolve_bone(target_arm, t)
        if tn and s in source_arm.data.bones:
            pares.append((s, tn))
    if not pares:
        raise ValueError("nenhum osso do mapa encontrado no alvo")
    sb, tb = source_arm.data.bones, target_arm.data.bones
    corr = {}
    for s, t in pares:
        dir_s = (sb[s].tail_local - sb[s].head_local).normalized()
        dir_t = Fi @ (tb[t].tail_local - tb[t].head_local).normalized()
        corr[t] = (s, dir_t.rotation_difference(dir_s), sb[s].matrix_local.to_quaternion().inverted())
    raiz_s = d["root"]["source"]
    raiz_t = resolve_bone(target_arm, d["root"]["target"])
    esc = (tb[raiz_t].head_local.z / max(sb[raiz_s].head_local.z, 1e-6)) if raiz_t else 1.0
    if target_arm.animation_data:
        target_arm.animation_data.action = None
    for pb in target_arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.matrix_basis = Matrix.Identity(4)
    ordem = sorted((b for b in tb), key=_depth)
    niveis = sorted({_depth(tb[t]) for t in corr} | ({_depth(tb[raiz_t])} if raiz_t else set()))
    scene = bpy.context.scene
    for frame in range(int(frame_start), int(frame_end) + 1, max(1, int(step))):
        scene.frame_set(frame)
        posto = {}
        for b in ordem:     # matriz no espaço da armature de todos os ossos, raiz primeiro
            P = posto[b.parent.name] if b.parent else Matrix.Identity(4)
            rest_rel = b.parent.matrix_local.inverted() @ b.matrix_local if b.parent else b.matrix_local
            M = P @ rest_rel
            if b.name in corr:
                s, C, src_rest_inv = corr[b.name]
                D = source_arm.pose.bones[s].matrix.to_quaternion() @ src_rest_inv
                R = F @ D @ C @ Fi @ b.matrix_local.to_quaternion()
                pos = M.to_translation()
                if b.name == raiz_t:
                    delta = source_arm.pose.bones[raiz_s].head - sb[raiz_s].head_local
                    pos = b.head_local + (F @ delta) * esc
                M = Matrix.Translation(pos) @ R.to_matrix().to_4x4()
            posto[b.name] = M
        for nivel in niveis:
            for t in corr:
                if _depth(tb[t]) != nivel:
                    continue
                pb = target_arm.pose.bones[t]
                pb.matrix = posto[t]
                pb.keyframe_insert("rotation_quaternion", frame=frame)
                if t == raiz_t:
                    pb.keyframe_insert("location", frame=frame)
            bpy.context.view_layer.update()
    return len(corr)
