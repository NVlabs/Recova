# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Visual-only material edits: configured surfaces and the mahjong gripper finish.

Nothing here changes collision geometry, masses, contacts or actuators.
"""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

from ..config import SurfaceAppearance
from ..storage import hashed_name, write_json

SCALAR_SURFACE_ATTRIBUTES = {"specular", "shininess", "reflectance"}


def _join(values):
    return " ".join(map(str, values))


def _surface_settings(name, spec, config, values):
    """The configured surface with any `surface` parameter values applied."""
    raw = spec.model_dump()
    for parameter in config.scene.parameters:
        if parameter.element != "surface" or parameter.target != name:
            continue
        value = values[parameter.name]
        if parameter.attribute == "texture_index":
            if len(value) != 1 or value[0] != int(value[0]):
                raise ValueError("Texture choice must be an integer index")
            raw[parameter.attribute] = int(value[0])
        elif parameter.attribute in SCALAR_SURFACE_ATTRIBUTES:
            if len(value) != 1:
                raise ValueError("Surface scalar needs one value")
            raw[parameter.attribute] = value[0]
        else:
            raw[parameter.attribute] = value
    return SurfaceAppearance.model_validate(raw)


def apply_surfaces(root, config, values, destination):
    """Bind each configured surface to its geoms through a new texture and material."""
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    snapshots = {}
    for name, spec in config.scene.surfaces.items():
        surface = _surface_settings(name, spec, config, values)
        texture = surface.textures[surface.texture_index]
        texture_name = "twin_surface_" + name + "_texture"
        material_name = "twin_surface_" + name + "_material"
        if any(node.get("name") in {texture_name, material_name} for node in asset):
            raise ValueError("Surface asset name collision")

        attributes = {"name": texture_name, "type": "2d"}
        if texture.file:
            source = Path(texture.file)
            target = Path(destination) / "assets" / hashed_name(source)
            shutil.copy2(source, target)
            attributes["file"] = "assets/" + target.name
        else:
            attributes.update(
                builtin=texture.builtin,
                width="256",
                height="256",
                mark=texture.mark,
                random=str(texture.random),
            )
            attributes.update(
                {key: _join(getattr(texture, key)) for key in ("rgb1", "rgb2", "markrgb")}
            )
        ET.SubElement(asset, "texture", **attributes)
        ET.SubElement(
            asset,
            "material",
            name=material_name,
            texture=texture_name,
            texuniform="false",
            rgba=_join(surface.rgba),
            texrepeat=_join(surface.texrepeat),
            specular=str(surface.specular),
            shininess=str(surface.shininess),
            reflectance=str(surface.reflectance),
        )
        for geom_name in surface.geoms:
            matches = [n for n in root.iter("geom") if n.get("name") == geom_name]
            if len(matches) != 1:
                raise ValueError("Surface must bind one named geom: " + geom_name)
            matches[0].set("material", material_name)
            matches[0].set("rgba", "1 1 1 1")
        snapshots[name] = {
            "settings": surface.model_dump(),
            "selected_texture": texture.label,
            "scope": "Visual appearance only; shape, mass and collision remain unchanged.",
        }
    if snapshots:
        write_json(Path(destination) / "surface_appearance.json", snapshots)
    unknown = [
        p.target
        for p in config.scene.parameters
        if p.element == "surface" and p.target not in config.scene.surfaces
    ]
    if unknown:
        raise ValueError("Unknown surface: " + ",".join(unknown))


def match_gripper_to_arm(root):
    """Give the legacy station's gripper the arm's dark material, including geom colors.

    Returns a record of the change. Used by the mahjong builder.
    """
    arm = root.find("asset/material[@name='black']")
    gripper = root.find("asset/material[@name='recorded_gripper_finish']")
    if arm is None or gripper is None:
        raise ValueError("Expected legacy YAM arm and gripper materials")
    before = deepcopy(gripper.attrib)
    gripper.attrib.clear()
    gripper.attrib.update(arm.attrib)
    gripper.set("name", "recorded_gripper_finish")
    affected = []
    for geom in root.iter("geom"):
        if geom.get("material") == "recorded_gripper_finish":
            # The imported gripper geoms carry explicit colors that override
            # the material color, so the material alone is not enough.
            geom.set("rgba", arm.get("rgba", "0.25 0.25 0.25 1"))
            affected.append(geom.get("name"))
    if not affected:
        raise ValueError("No gripper geometry used the expected material")
    return {
        "reference_material": "black",
        "before": before,
        "after": dict(gripper.attrib),
        "affected_geoms": affected,
        "scope": "Material and geom colors only; no geometry, contact, mass or actuator changes.",
    }
