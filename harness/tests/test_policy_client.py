# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP policy client: wire format, instruction normalization and chunk handling,
against the simulated policy server."""

import numpy as np
import pytest

from failrecover.policy_client import (
    HttpPolicyClient,
    check_server,
    decode_array,
    encode_array,
    normalize_instruction,
)
from failrecover.sim import SimPolicyServer, SimRobotEnv


def test_instruction_normalization():
    assert normalize_instruction(
        "  Stand the fallen tile upright\n and insert it to the row. "
    ) == ("stand the fallen tile upright and insert it to the row")
    assert normalize_instruction("Done?!") == "done"
    assert normalize_instruction(None) == ""


def test_array_wire_format_round_trips():
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    wire = encode_array(arr)
    assert wire["dtype"] == "<f4" and wire["shape"] == [2, 3, 4]
    np.testing.assert_array_equal(decode_array(wire), arr)


@pytest.fixture(scope="module")
def sim_server():
    server = SimPolicyServer()
    url = server.start()
    yield server, url
    server.stop()


def test_chunk_is_split_and_clipped_to_the_action_bounds(sim_server):
    server, url = sim_server
    env = SimRobotEnv(pace=0.0)
    obs = env.reset()
    client = HttpPolicyClient(url, "Draw a tile.", action_bounds=env.action_bounds())
    action, info = client.get_action(obs)
    chunk = info["action_chunk"]
    assert chunk["left_joint_pos"].shape == (30, 6) and chunk["right_gripper_pos"].shape == (30, 1)
    assert set(action) == {
        "left_joint_pos",
        "left_gripper_pos",
        "right_joint_pos",
        "right_gripper_pos",
    }
    low, high = env.action_bounds()["left_joint_pos"]
    assert np.all(chunk["left_joint_pos"] >= low) and np.all(chunk["left_joint_pos"] <= high)
    assert info["forward_time_ms"] > 0
    assert server.requests >= 1
    assert client.reset() == {}


def test_health_check(sim_server):
    _, url = sim_server
    assert check_server(url) is None
    assert check_server("http://127.0.0.1:9") is not None
