# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operation without leader arms: the leaderless wrapper and the session's
handling of an intervention that no human can take over."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

from failrecover.session import FailRecoverSession
from failrecover.wrappers import LeaderlessPolicyWrapper


class _Policy:
    def __init__(self, source=None):
        self.source = source
        self.resets = 0

    def get_action(self, _observation):
        action = {"left_joint_pos": [0.0] * 6}
        if self.source is not None:
            action["source"] = self.source
        return action, {"forward_time_ms": 3.0}

    def reset(self):
        self.resets += 1
        return {"reset": True}


def test_tags_policy_actions_without_constructing_teleop():
    inner = _Policy()
    policy = LeaderlessPolicyWrapper(inner)

    action, info = policy.get_action({})

    assert action["source"] == "policy"
    assert info["intervention_state"] == "policy_control"
    assert info["intervention_active"] is False
    assert policy.leader_arms_enabled is False
    assert policy._last_action == action
    assert policy.reset() == {"reset": True}
    assert policy._last_action is None
    assert inner.resets == 1


def test_preserves_pausable_hold_provenance():
    action, _ = LeaderlessPolicyWrapper(_Policy("hold")).get_action({})
    assert action["source"] == "hold"


def test_unhandled_intervention_homes_discards_and_does_not_wait():
    session = FailRecoverSession.__new__(FailRecoverSession)
    session.task_name = "test_task"
    session.consec = {}
    session.consec_limit = 2
    session.pending_label = ""
    session.recovery_instruction = ""
    session.scene_intact = None
    session.lock = threading.Lock()
    session.state = "rollout"
    session.leader_arms_enabled = False
    session.recover_policy = None
    session.meta = SimpleNamespace()
    session.env = Mock()
    session.env.reset.return_value = ({}, {})
    session.obs = {}
    session.ep_steps = 12
    session.bag = None
    session._resume_needs_home = True
    session._bag_actor = Mock()
    session._anchor_at_home = Mock()
    session._disarm_continuous = Mock(return_value=True)
    session.log_event = Mock()
    session._reset_round_state = Mock()
    session._await_human = Mock()

    session._start_intervention(
        {"intervene": True, "reason": "test verdict", "scene_intact": True, "recovery": ""}
    )

    session.env.reset.assert_called_once_with(
        options={"discard_episode": True, "skip_next_episode": True, "force_reset": True}
    )
    session._anchor_at_home.assert_called_once_with()
    session._disarm_continuous.assert_called_once_with()
    session._reset_round_state.assert_called_once_with()
    session._await_human.assert_not_called()
    assert session._resume_needs_home is False
