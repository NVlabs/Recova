# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check model selection and the local report without contacting a model provider."""

import shutil

import pytest

from digital_twin.autobuild import providers
from digital_twin.gallery import Gallery, movie, render, render_html, write_gallery
from digital_twin.storage import read_json
from digital_twin.workflow import Options, run


def test_build_defaults_and_model_selection():
    opts = Options(recording="episode", model="gpt-6.3-astra")
    assert opts.provider == "openai"
    assert opts.settings().engine == "cycles"
    assert providers.select("auto", "claude-custom")[0] == "claude"
    assert providers.select("auto", "custom-model", "other-cli") == ("command", "custom-model")


def test_report_preserves_multiple_skills_and_instructions(tmp_path):
    gallery = Gallery(tmp_path, "Rings", "Stack the green ring.")

    def clip(name):
        for ext in ("mp4", "jpg"):
            (gallery.media / f"{name}.{ext}").write_bytes(b"clip")
        return dict(file=name, duration=1, speed=2, width=640, height=360)

    gallery.view("film", "Sim", clip("sim"))
    for skill in ("recenter", "level"):
        gallery.pair(
            skill=skill,
            title=skill.title(),
            case=skill,
            name=skill,
            instruction=f"{skill.title()} the ring.",
            failure=clip(f"{skill}-failure"),
            repair=clip(f"{skill}-recovery"),
        )
        gallery.publish("Rendering")
    data = read_json(tmp_path / "gallery.json")
    assert len(data["skills"]) == len(data["recovery"]) == 2
    for html in (gallery.index.read_text(), render_html(data, live=False)):
        assert "Recenter the ring." in html and "Level the ring." in html
        assert "Recovery instruction" in html and "Failure" in html
    data["recovery"][0]["instruction"] = " "
    with pytest.raises(ValueError, match="text instruction"):
        write_gallery(tmp_path, data)


def test_local_build_renders_cycles_video(twin, monkeypatch):
    monkeypatch.delenv("RECOVA_RENDERER", raising=False)
    if not shutil.which("ffprobe"):
        pytest.skip("ffprobe is required for video verification")
    try:
        render.check_tools(render.Settings())
    except FileNotFoundError as error:
        pytest.skip(str(error))
    result = run(
        twin=twin,
        build_only=True,
        serve=False,
        views="film",
        quality="draft",
        width=160,
        fps=3,
        samples=1,
        device="cpu",
    )
    assert result.status == "completed" and result.index.is_file()
    data = read_json(result.index.parent / "gallery.json")
    assert data["renderer"] == "Blender Cycles" and data["physics"] == "MuJoCo"
    (video,) = data["twin"]
    path = result.index.parent / "media" / (video["file"] + ".mp4")
    movie.inspect(path, video["frames"], (160, 90), 3 * data["speed"])
    cache = twin / "build/work/workflow/renders" / video["file"]
    assert (cache / "render.json").is_file()
    assert not (cache / "cycles.log").exists() and not (cache / "scene.npz").exists()
