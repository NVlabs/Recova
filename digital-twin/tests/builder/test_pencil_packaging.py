# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contact geometry checks for the pencil-packaging reconstruction."""

import copy
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from digital_twin.builders.box_replay import apply_box_fit
from digital_twin.builders.pencil_box import add_objects
from digital_twin.builders.pencil_replay import apply_packaging_revision


def packaging_root(poses):
    root = ET.fromstring("""<mujoco>
      <compiler angle="radian"/>
      <option timestep="0.001" integrator="implicitfast" cone="elliptic"/>
      <default><geom solref="0.004 1" solimp="0.95 0.99 0.001"/></default>
      <asset/><worldbody><geom name="table" type="plane" size="1 1 .01"/></worldbody>
    </mujoco>""")
    add_objects(
        root,
        {
            "objects": {
                name: {"position": pos, "quaternion": [1, 0, 0, 0]} for name, pos in poses.items()
            }
        },
    )
    return root


def packaging_model(poses):
    root = packaging_root(poses)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def test_tray_can_slide_through_hollow_sleeve_without_intersection():
    m = packaging_model(
        {
            "apple_pencil": [0, 0.3, 0.004],
            "pencil_sleeve": [0, 0, 0.0001],
            "pencil_tray": [-0.002, 0, 0.0016],
        }
    )
    d = mujoco.MjData(m)
    adr = m.joint("pencil_tray_free").qposadr[0]
    ids = {m.body(name).id for name in ("pencil_tray", "pencil_sleeve")}
    for displacement in np.linspace(0, 0.19, 20):
        d.qpos[adr] = -0.002 - displacement
        mujoco.mj_forward(m, d)
        for contact in d.contact:
            if {m.geom_bodyid[g] for g in (contact.geom1, contact.geom2)} == ids:
                assert contact.dist >= -1e-7, "The sleeve must not have a filled collision hull"
    # Its walls still stop transverse motion.
    d.qpos[adr : adr + 2] = [-0.02, 0.003]
    mujoco.mj_forward(m, d)
    assert any(
        {m.geom_bodyid[g] for g in (c.geom1, c.geom2)} == ids and c.dist < -0.0005
        for c in d.contact
    )


def test_pencil_settles_inside_recess_and_stays_below_sleeve_roof():
    m = packaging_model(
        {
            "apple_pencil": [0, 0.001, 0.035],
            "pencil_sleeve": [0.4, 0, 0.0001],
            "pencil_tray": [0, 0, 0.0001],
        }
    )
    d = mujoco.MjData(m)
    penetration = 0.0
    for _ in range(1500):
        mujoco.mj_step(m, d)
        if d.ncon:
            penetration = max(penetration, float(-d.contact.dist.min()))
    mujoco.mj_forward(m, d)
    relative = d.body("pencil_tray").xmat.reshape(3, 3).T @ (
        d.body("apple_pencil").xpos - d.body("pencil_tray").xpos
    )
    assert abs(relative[1]) < 0.002
    assert 0.005 < relative[2] < 0.009
    assert relative[2] + 0.00445 < 0.0188 - 0.0012
    # A 30 mm drop can transiently compress the soft contacts at 1 ms steps;
    # penetration must remain less than the 1.6 mm floor thickness.
    assert penetration < 0.0012
    assert min((c.dist for c in d.contact), default=0) > -0.0001
    ids = {m.body(name).id for name in ("apple_pencil", "pencil_tray")}
    assert any({m.geom_bodyid[g] for g in (c.geom1, c.geom2)} == ids for c in d.contact)
    assert not any(w.number for w in d.warning)


def test_paper_attachment_yields_under_a_brush_and_recovers():
    root = packaging_root(
        {
            "apple_pencil": [0.4, 0.3, 0.004],
            "pencil_sleeve": [0.4, 0, 0.0001],
            "pencil_tray": [0, 0, 0.01],
        }
    )
    # Clamp the tray in this material fixture, then brush the paper from below.
    tray = root.find(".//body[@name='pencil_tray']")
    tray.remove(tray.find("freejoint"))
    pusher = ET.SubElement(
        root.find("worldbody"), "body", name="brush", mocap="true", pos="-.114 -.008 .004"
    )
    ET.SubElement(pusher, "geom", name="brush", type="sphere", size=".002")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    for _ in range(400):
        mujoco.mj_step(m, d)
    adr = m.joint("paper_attachment_bend").qposadr[0]
    rest = d.qpos[adr : adr + 4].copy()
    penetration = 0.0
    touched = False
    for z in np.linspace(0.004, 0.019, 300):
        d.mocap_pos[0, 2] = z
        mujoco.mj_step(m, d)
        for c in d.contact:
            if m.geom("brush").id in [c.geom1, c.geom2]:
                touched = True
                penetration = max(penetration, float(-c.dist))
    deflection = float(2 * np.arccos(np.clip(abs(rest @ d.qpos[adr : adr + 4]), 0, 1)))
    assert touched and deflection > 0.15
    assert penetration < 0.001
    d.mocap_pos[0, 2] = 0.004
    for _ in range(800):
        mujoco.mj_step(m, d)
    recovery_error = float(2 * np.arccos(np.clip(abs(rest @ d.qpos[adr : adr + 4]), 0, 1)))
    assert recovery_error < 0.08
    assert not any(w.number for w in d.warning)


def test_upright_paper_bends_locally_under_finger_contact_and_recovers():
    root = packaging_root(
        {
            "apple_pencil": [0.4, 0.3, 0.004],
            "pencil_sleeve": [0.4, 0, 0.0001],
            "pencil_tray": [0, 0, 0.01],
        }
    )
    root.find(".//geom[@name='table']").set("name", "worktop")
    apply_packaging_revision(
        root,
        {
            "paper_fold_height_m": 0.03,
            "sleeve_table_sliding_friction": 0.22,
            "paper_upright_bending": {"segments": 3, "stiffness": 0.008, "damping": 0.00013},
            "paper_surface_contact": {"time_constant_s": 0.002, "solmix": 1000},
            "evidence": "A fingertip brushes the upper panel of the folded paper.",
        },
    )
    tray = root.find(".//body[@name='pencil_tray']")
    tray.remove(tray.find("freejoint"))
    brush = ET.SubElement(
        root.find("worldbody"), "body", name="brush", mocap="true", pos="-.136 -.005 .038"
    )
    ET.SubElement(
        brush,
        "geom",
        name="brush",
        type="box",
        size=".005 .008 .008",
        friction=".8 .005 .0001",
        priority="1",
    )
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    for _ in range(400):
        mujoco.mj_step(m, d)
    addresses = [m.joint(f"paper_upright_bend_{i}").qposadr[0] for i in (1, 2)]
    rest = [d.qpos[a : a + 4].copy() for a in addresses]

    def local_bend():
        return max(
            2 * np.arccos(np.clip(abs(q @ d.qpos[a : a + 4]), 0, 1))
            for a, q in zip(addresses, rest, strict=True)
        )

    penetration = 0.0
    deflection = 0.0
    touched = False
    for x in np.linspace(-0.136, -0.113, 350):
        d.mocap_pos[0, 0] = x
        mujoco.mj_step(m, d)
        deflection = max(deflection, local_bend())
        for c in d.contact:
            if m.geom("brush").id in (c.geom1, c.geom2):
                touched = True
                penetration = max(penetration, -float(c.dist))
    assert touched and deflection > 0.2
    assert penetration < 0.001
    d.mocap_pos[0, 0] = -0.136
    for _ in range(1000):
        mujoco.mj_step(m, d)
    assert local_bend() < 0.02
    assert not any(w.number for w in d.warning)


@pytest.mark.parametrize("longitudinal_offset", [-0.008, 0.008])
def test_rounded_entrance_guides_an_offset_pencil_into_the_recess(longitudinal_offset):
    m = packaging_model(
        {
            "apple_pencil": [longitudinal_offset, 0, 0.028],
            "pencil_sleeve": [0.4, 0, 0.0001],
            "pencil_tray": [0, 0, 0.0001],
        }
    )
    d = mujoco.MjData(m)
    for _ in range(2500):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    tray_R = d.body("pencil_tray").xmat.reshape(3, 3)
    relative = tray_R.T @ (d.body("apple_pencil").xpos - d.body("pencil_tray").xpos)
    axis = tray_R.T @ d.body("apple_pencil").xmat.reshape(3, 3)[:, 0]
    assert 0.005 < relative[2] < 0.0075, "The pencil must reach the recess floor"
    assert abs(axis[2]) < np.sin(np.deg2rad(1)), "The pencil must settle within one degree of level"
    assert relative[2] + abs(axis[2]) * 0.083 + 0.00445 < 0.0188 - 0.0012
    assert min((c.dist for c in d.contact), default=0) > -0.0001
    assert not any(w.number for w in d.warning)


def test_explicit_sleeve_material_allows_sliding_without_changing_other_contacts():
    root = packaging_root(
        {
            "apple_pencil": [0, 0.4, 0.004],
            "pencil_sleeve": [0, 0, 0.0001],
            "pencil_tray": [0, 0.7, 0.0001],
        }
    )
    table = root.find(".//geom[@name='table']")
    table.set("name", "worktop")
    table.set("friction", ".65 .005 .0001")
    displacements = []
    for revised in (False, True):
        scene = copy.deepcopy(root)
        if revised:
            apply_packaging_revision(
                scene,
                {
                    "paper_fold_height_m": 0.030,
                    "sleeve_table_sliding_friction": 0.22,
                    "evidence": "Material sliding regression fixture.",
                },
            )
        m = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
        d = mujoco.MjData(m)
        sleeve = m.body("pencil_sleeve").id
        for _ in range(300):
            mujoco.mj_step(m, d)
        start = d.body(sleeve).xpos[0]
        # 0.18 N is below the old static threshold (0.65*m*g), but above
        # the reconstructed cardboard threshold (0.22*m*g).
        d.xfrc_applied[sleeve, 0] = 0.18
        for _ in range(350):
            mujoco.mj_step(m, d)
        displacements.append(d.body(sleeve).xpos[0] - start)
        assert not any(w.number for w in d.warning)
        # The pen/roof interface must retain its original material law.
        d.xfrc_applied[:] = 0
        mujoco.mj_forward(m, d)
        adr = m.joint("apple_pencil_free").qposadr[0]
        sleeve_adr = m.joint("pencil_sleeve_free").qposadr[0]
        d.qpos[adr : adr + 3] = d.body(sleeve).xpos + d.body(sleeve).xmat.reshape(3, 3) @ [
            0,
            0,
            0.0237,
        ]
        d.qpos[adr + 3 : adr + 7] = d.qpos[sleeve_adr + 3 : sleeve_adr + 7]
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        roof_pairs = [
            c
            for c in d.contact
            if {m.geom(g).name for g in (c.geom1, c.geom2)} == {"pencil_barrel", "sleeve_top"}
        ]
        assert roof_pairs and all(c.friction[0] == 0.65 for c in roof_pairs)
    assert abs(displacements[0]) < 0.001
    assert displacements[1] > 0.025


def test_detached_tray_can_climb_sleeve_lip_and_close_under_a_small_push():
    root = packaging_root(
        {
            "apple_pencil": [0.4, 0.3, 0.005],
            "pencil_sleeve": [0, 0, 0.0001],
            "pencil_tray": [-0.214, 0, 0.0001],
        }
    )
    root.find(".//geom[@name='table']").set("friction", ".65 .005 .0001")
    sleeve = root.find(".//body[@name='pencil_sleeve']")
    sleeve.remove(sleeve.find("freejoint"))
    final_positions = []
    for fitted in (False, True):
        scene = copy.deepcopy(root)
        if fitted:
            apply_box_fit(
                scene,
                {
                    "outer_width_increase_m": 0.006,
                    "entrance_bevel_m": 0.006,
                    "gripper_friction": [0.3, 0.001, 0.00003],
                    "evidence": "Detached tray starts on the table outside the sleeve.",
                },
            )
        m = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
        d = mujoco.MjData(m)
        for _ in range(400):
            mujoco.mj_step(m, d)
        # The fixture braces the sleeve and pushes the free tray. Its pose is
        # never prescribed: it must climb the lip through normal contact.
        d.xfrc_applied[m.body("pencil_tray").id, 0] = 0.12
        penetration = 0.0
        for _ in range(2500):
            mujoco.mj_step(m, d)
            if d.ncon:
                penetration = max(penetration, -float(d.contact.dist.min()))
        mujoco.mj_forward(m, d)
        final_positions.append(d.body("pencil_tray").xpos.copy())
        assert penetration < 0.002
        assert not any(w.number for w in d.warning)
    assert final_positions[0][0] < -0.20, "The old square lip blocks entry from table height"
    assert -0.001 < final_positions[1][0] < 0.0005
    assert 0.0012 < final_positions[1][2] < 0.0014
