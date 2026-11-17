# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Policy-side wrappers the session adds around the policy chain."""

from __future__ import annotations

from .robot import copy_action, hold_action_from_proprio


class PausableHoldPolicy:
    """Freezes the wrapped policy chain while paused.

    When paused, get_action() returns the last action (or a hold of the
    measured pose) and never queries the inner policy, so the chunk queue and
    the policy server's session stay untouched. Resuming needs no reset: the
    robot held still, so the frozen chunk simply continues.
    """

    def __init__(self, policy):
        self.policy = policy
        self.paused = False
        self._last = None

    def get_action(self, observation):
        if self.paused:
            if self._last is not None:
                hold = copy_action(self._last)
            else:
                hold = hold_action_from_proprio(observation)
            hold["source"] = "hold"
            return hold, {}
        action, info = self.policy.get_action(observation)
        self._last = copy_action(action)
        return action, info

    def reset(self):
        self._last = None
        return self.policy.reset()


class LeaderlessPolicyWrapper:
    """Policy-only outer wrapper for stations run without leader arms.

    The session normally receives the intervention wrapper, which tags policy
    actions and reports its takeover state. This wrapper keeps that contract
    without a teleop device: there is never a takeover.
    """

    leader_arms_enabled = False

    def __init__(self, policy):
        self.policy = policy
        self._last_action = None

    def get_action(self, observation):
        action, info = self.policy.get_action(observation)
        action.setdefault("source", "policy")
        self._last_action = dict(action)
        return action, {
            **info,
            "intervention_state": "policy_control",
            "intervention_active": False,
        }

    def reset(self):
        self._last_action = None
        return self.policy.reset()

    # The takeover surface the session uses; nothing to do without leaders.

    def in_takeover(self) -> bool:
        return False

    def release_human(self):
        pass

    def clear_anchor(self):
        self._last_action = None

    def reset_gesture(self):
        pass
