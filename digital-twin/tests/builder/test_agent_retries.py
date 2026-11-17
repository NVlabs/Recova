# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reasoning-budget exhaustion, costs and bounded retries of the agent client."""

import copy
import json

import httpx
import pytest

from digital_twin.agent import AgentClient, aggregate_usage
from digital_twin.config import Agent, Pricing, Proposal

ANSWER = {
    "summary": "Completed proposal",
    "changes": [],
    "assumptions": [],
    "expected_effect": "No edit",
}


def response(protocol, status="completed", reason=None, output_tokens=23):
    reasoning = output_tokens if status != "completed" else 5
    result = {
        "model": "test-agent",
        "usage": {
            "input_tokens": 10,
            "output_tokens": output_tokens,
            "total_tokens": 10 + output_tokens,
            "output_tokens_details": {"reasoning_tokens": reasoning},
        },
    }
    if protocol == "responses":
        result.update(
            status=status,
            incomplete_details={"reason": reason} if reason else None,
            output=[
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": json.dumps(ANSWER)}],
                }
            ],
        )
    else:
        result["choices"] = [
            {"finish_reason": reason or "stop", "message": {"content": json.dumps(ANSWER)}}
        ]
    return result


def client(monkeypatch, protocol, responses, limit=512, retries=1):
    requests, records = [], {}

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=responses[len(requests) - 1])

    original = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs)
    )
    config = Agent(
        model="test-agent",
        protocol=protocol,
        require_api_key=False,
        max_output_tokens=256,
        max_output_tokens_limit=limit,
        retries=retries,
        pricing=Pricing(
            model="test-agent",
            input_per_million=1,
            output_per_million=2,
            source="test rates",
            as_of="2026-09-17",
        ),
    )

    def receipt(record):
        records[record["call_id"]] = copy.deepcopy(record)

    return AgentClient(config, receipt, api_key=""), requests, records


@pytest.mark.parametrize(
    "protocol,reason,budget_key",
    [
        ("responses", "max_output_tokens", "max_output_tokens"),
        ("chat_completions", "length", "max_completion_tokens"),
    ],
)
def test_output_exhaustion_retries_with_larger_budget_and_preserves_cost(
    monkeypatch, tmp_path, protocol, reason, budget_key
):
    api, requests, records = client(
        monkeypatch, protocol, [response(protocol, "incomplete", reason, 256), response(protocol)]
    )
    result = api.call("proposal", {"task": "test"}, [], Proposal, tmp_path)
    assert result.summary == ANSWER["summary"]
    assert [r[budget_key] for r in requests] == [256, 512]
    assert all(r["model"] == "test-agent" for r in requests)

    def effort(request):
        return (
            request["reasoning"]["effort"]
            if protocol == "responses"
            else request["reasoning_effort"]
        )

    assert all(effort(r) == "max" for r in requests)
    if protocol == "responses":
        assert requests[0]["input"] == requests[1]["input"]
    else:
        assert requests[0]["messages"] == requests[1]["messages"]
    rows = list(records.values())
    assert len(rows) == 2 and [r["status"] for r in rows] == ["incomplete", "completed"]
    assert rows[0]["next_max_output_tokens"] == 512
    total = aggregate_usage(rows)
    assert total["total_tokens"] == 299 and total["estimated_cost_usd"] == pytest.approx(0.000578)
    assert (tmp_path / "proposal.json").is_file()


@pytest.mark.parametrize(
    "status,reason",
    [("incomplete", "content_filter"), ("incomplete", None), ("failed", "max_output_tokens")],
)
def test_non_budget_termination_is_not_retried_or_parsed(monkeypatch, tmp_path, status, reason):
    api, requests, records = client(
        monkeypatch, "responses", [response("responses", status, reason, 256)]
    )
    with pytest.raises(ValueError, match="did not complete"):
        api.call("proposal", {}, [], Proposal, tmp_path)
    assert len(requests) == 1 and len(records) == 1
    assert not (tmp_path / "proposal.json").exists()
    assert next(iter(records.values()))["incomplete_reason"] == reason
    assert aggregate_usage(list(records.values()))["total_tokens"] == 266


@pytest.mark.parametrize(
    "limit,retries,expected", [(256, 1, [256]), (512, 0, [256]), (400, 3, [256, 400])]
)
def test_retry_cap_and_attempt_limit_stop_partial_results(
    monkeypatch, tmp_path, limit, retries, expected
):
    responses = [response("responses", "incomplete", "max_output_tokens", n) for n in expected]
    api, requests, records = client(monkeypatch, "responses", responses, limit, retries)
    with pytest.raises(ValueError, match="exhausted.*including reasoning"):
        api.call("proposal", {}, [], Proposal, tmp_path)
    assert [r["max_output_tokens"] for r in requests] == expected
    assert len(records) == len(expected)
    assert not (tmp_path / "proposal.json").exists()


def test_retry_ceiling_cannot_be_below_initial_budget():
    with pytest.raises(ValueError, match="at least max_output_tokens"):
        Agent(max_output_tokens=512, max_output_tokens_limit=256)
