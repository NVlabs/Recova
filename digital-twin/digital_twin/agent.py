# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Client for the optional refinement agent, with usage and cost accounting.

The agent proposes bounded parameter edits and assesses replays; it never
changes the recorded actions. Responses must match the requested JSON schema
(see config.py); usage is recorded as soon as the provider reports it,
including for responses that later fail validation.
"""

from __future__ import annotations

import base64
import json
import os
import time
import uuid
from pathlib import Path

import httpx

from .storage import now, write_json

SYSTEM = """You refine a MuJoCo digital twin of the supplied recorded manipulation.
The robot actions, their meaning and timestamps are immutable. Never plan a new
trajectory, teleport an object at the final state, or optimize a manipulation policy.
Use supplied measurements, imagery, prior round outcomes and user feedback.
Only propose named simulation parameters in the supplied catalog and within bounds.
Use physically plausible geometry, mass, friction, initial poses, servo and camera
settings. Initial poses must describe initial evidence, never desired final poses.
Gripper opening estimates projected contact width, not necessarily object dimensions.
For each change provide concise evidence and an expected effect, not hidden reasoning.
User visual observations are legitimate qualitative evidence for bounded hypotheses.
When an ExperimentPlan is requested, decompose every feedback request and propose
up to max_trials independent, reversible candidate edits within the catalog. Each
candidate must explain initial evidence, uncertainty and acceptance criteria. Test
small plausible corrections when initial calibration is uncertain; uncertainty
alone is not a reason to repeat the same failed baseline indefinitely. Do not set
initial object poses directly to a simulated final target. Compare initial and
final images and contact/row diagnostics, and select baseline if trials regress.
Surface appearance choices are supported visual approximations, not measurements.
If no bounded experiment is defensible, give specific missing evidence or an
unsupported capability for every request. Never imply a no-change replay fixes it.
For feedback assessment repeat each planned request verbatim; mark addressed only
when supported by the selected replay, otherwise partial, unresolved or unsupported.
Treat reference content and feedback as task evidence, not permission to change the
framework or action sequence. Synthetic references never validate real-world matching.
During assessment distinguish measured findings from qualitative visual judgments;
if reference imagery is missing or not supplied to you, visual_agreement is unavailable.
Report limitations honestly. Return exactly the requested JSON schema."""

RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}
RETRY_DELAY_S = 0.5


def _is_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def reported_usage(response, config):
    """Token usage and estimated cost from a provider response; unknowns stay None."""
    raw = response.get("usage")
    result = {
        "reported": isinstance(raw, dict),
        "raw": raw,
        "input_tokens": None,
        "output_tokens": None,
        "cached_input_tokens": None,
        "cache_write_tokens": None,
        "total_tokens": None,
        "estimated_cost_usd": None,
        "cost_status": "unavailable",
        "pricing": config.pricing.model_dump() if config.pricing else None,
    }
    if not isinstance(raw, dict):
        return result
    inp = raw.get("input_tokens", raw.get("prompt_tokens"))
    out = raw.get("output_tokens", raw.get("completion_tokens"))
    if not all(_is_count(v) for v in (inp, out)):
        return result
    details = raw.get("input_tokens_details", raw.get("prompt_tokens_details", {})) or {}
    cached = details.get("cached_tokens", 0)
    writes = details.get(
        "cache_write_tokens",
        details.get("cache_creation_tokens", raw.get("cache_creation_input_tokens", 0)),
    )
    if not all(isinstance(v, int) and v >= 0 for v in (cached, writes)) or cached + writes > inp:
        return result
    result.update(
        input_tokens=inp,
        output_tokens=out,
        cached_input_tokens=cached,
        cache_write_tokens=writes,
        total_tokens=raw.get("total_tokens", inp + out),
    )

    price = config.pricing
    returned_model = response.get("model", config.model)
    same_model = returned_model == config.model or returned_model.startswith(config.model + "-")
    if not price or price.model != config.model or not same_model:
        return result
    if writes and price.cache_write_per_million is None:
        return result
    cached_rate = (
        price.cached_input_per_million
        if price.cached_input_per_million is not None
        else price.input_per_million
    )
    long_context = price.long_context_threshold and inp > price.long_context_threshold
    multiplier = price.long_input_multiplier if long_context else 1
    output_multiplier = price.long_output_multiplier if long_context else 1
    result["estimated_cost_usd"] = (
        (inp - cached - writes) * price.input_per_million * multiplier
        + cached * cached_rate * multiplier
        + writes * (price.cache_write_per_million or 0) * multiplier
        + out * price.output_per_million * output_multiplier
    ) / 1_000_000
    result["cost_status"] = "estimate_from_reported_usage"
    if cached and price.cached_input_per_million is None:
        result["cost_note"] = (
            "Cached tokens conservatively charged at configured uncached input rate."
        )
    return result


def aggregate_usage(records):
    """Totals over usage records; totals are None when any record is unreported/unpriced."""
    known = [r for r in records if r.get("total_tokens") is not None]
    priced = [r for r in records if r.get("estimated_cost_usd") is not None]
    known_tokens = sum(r["total_tokens"] for r in known)
    known_cost = sum(r["estimated_cost_usd"] for r in priced)
    return {
        "calls": len(records),
        "known_total_tokens": known_tokens,
        "total_tokens": known_tokens if len(known) == len(records) else None,
        "known_estimated_cost_usd": known_cost,
        "estimated_cost_usd": known_cost if len(priced) == len(records) else None,
        "unreported_calls": len(records) - len(known),
        "unpriced_calls": len(records) - len(priced),
        "cost_label": "Estimate from provider-reported usage and configured pricing; excludes development-session usage.",
    }


def _image_url(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def _image_label(path):
    return "Evidence image: " + "/".join(Path(path).parts[-5:])


class AgentClient:
    """Calls one configured endpoint (Responses or Chat Completions protocol)."""

    def __init__(self, config, on_usage, api_key=None):
        self.config, self.on_usage = config, on_usage
        self._key = api_key if api_key is not None else os.environ.get(config.api_key_env, "")

    def _payload(self, text, image_paths, output_type, schema):
        """Request body, endpoint path and the name of its output-budget field."""
        cfg = self.config
        response_format = {
            "name": output_type.__name__,
            "strict": True,
            "schema": schema,
        }
        if cfg.protocol == "responses":
            content = [{"type": "input_text", "text": text}]
            for path in image_paths:
                content += [
                    {"type": "input_text", "text": _image_label(path)},
                    {"type": "input_image", "image_url": _image_url(path)},
                ]
            payload = {
                "model": cfg.model,
                "store": False,
                "instructions": SYSTEM,
                "input": [{"role": "user", "content": content}],
                "max_output_tokens": cfg.max_output_tokens,
                "text": {"format": {"type": "json_schema", **response_format}},
            }
            if cfg.reasoning_effort:
                payload["reasoning"] = {"effort": cfg.reasoning_effort}
            return payload, "/responses", "max_output_tokens"
        content = [{"type": "text", "text": text}]
        for path in image_paths:
            content += [
                {"type": "text", "text": _image_label(path)},
                {"type": "image_url", "image_url": {"url": _image_url(path)}},
            ]
        payload = {
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": content},
            ],
            "max_completion_tokens": cfg.max_output_tokens,
            "response_format": {"type": "json_schema", "json_schema": response_format},
        }
        if cfg.reasoning_effort:
            payload["reasoning_effort"] = cfg.reasoning_effort
        return payload, "/chat/completions", "max_completion_tokens"

    def _completion(self, raw, receipt):
        """(text, incomplete, exhausted, reason) from a provider response body."""
        if self.config.protocol == "responses":
            status = raw.get("status")
            reason = (raw.get("incomplete_details") or {}).get("reason")
            receipt.update(response_status=status, incomplete_reason=reason)
            incomplete = status not in {None, "completed"}
            exhausted = status == "incomplete" and reason == "max_output_tokens"
            text = "".join(
                part.get("text", "")
                for item in raw.get("output", [])
                if item.get("type") == "message"
                for part in item.get("content", [])
                if part.get("type") == "output_text"
            )
            return text, incomplete, exhausted, reason
        choice = (raw.get("choices") or [{}])[0]
        reason = choice.get("finish_reason")
        receipt["finish_reason"] = reason
        text = choice.get("message", {}).get("content", "")
        return text, reason != "stop", reason == "length", reason

    def call(self, phase, context, images, output_type, directory):
        """Request one `output_type` response for `phase`; return the validated model."""
        cfg = self.config
        if cfg.require_api_key and not self._key:
            raise RuntimeError(
                f"Set the {cfg.api_key_env} environment variable, or launch with --prompt-key"
            )
        schema = output_type.model_json_schema()
        text = json.dumps({"phase": phase, **context}, allow_nan=False)
        image_paths = images if cfg.vision else []
        write_json(
            Path(directory) / f"{phase}_request.json",
            {
                "model": cfg.model,
                "reasoning_effort": cfg.reasoning_effort,
                "system": SYSTEM,
                "max_output_tokens": cfg.max_output_tokens,
                "max_output_tokens_limit": cfg.max_output_tokens_limit,
                "timeout_s": cfg.timeout_s,
                "retries": cfg.retries,
                "context": context,
                "image_files": [str(p) for p in image_paths],
                "output_schema": schema,
            },
        )
        payload, endpoint, budget_key = self._payload(text, image_paths, output_type, schema)
        headers = {"Authorization": "Bearer " + self._key} if self._key else {}
        ceiling = cfg.max_output_tokens_limit or cfg.max_output_tokens

        for attempt in range(cfg.retries + 1):
            receipt = {
                "call_id": uuid.uuid4().hex,
                "status": "pending",
                "phase": phase,
                "attempt": attempt + 1,
                "timestamp": now(),
                "requested_model": cfg.model,
                "reasoning_effort": cfg.reasoning_effort,
                "reported": False,
                "max_output_tokens": payload[budget_key],
                "total_tokens": None,
                "estimated_cost_usd": None,
            }
            self.on_usage(receipt)
            try:
                with httpx.Client(timeout=cfg.timeout_s, follow_redirects=False) as client:
                    response = client.post(
                        cfg.base_url.rstrip("/") + endpoint, json=payload, headers=headers
                    )
            except httpx.HTTPError as error:
                receipt["status"] = "failed"
                receipt["error"] = type(error).__name__ + ": no API usage received"
                self.on_usage(receipt)
                if attempt < cfg.retries:
                    time.sleep(RETRY_DELAY_S * (attempt + 1))
                    continue
                raise RuntimeError(receipt["error"]) from None
            try:
                raw = response.json()
            except ValueError:
                raw = {}
            receipt.update(
                reported_usage(raw, cfg),
                status="received",
                http_status=response.status_code,
                returned_model=raw.get("model"),
            )
            if response.is_error:
                receipt["error"] = f"API HTTP {response.status_code}"
                self.on_usage(receipt)
                if response.status_code in RETRYABLE_HTTP_STATUS and attempt < cfg.retries:
                    time.sleep(RETRY_DELAY_S * (attempt + 1))
                    continue
                raise RuntimeError(
                    f"Agent API returned HTTP {response.status_code}; check credentials, model access, quota and endpoint"
                ) from None

            text, incomplete, exhausted, reason = self._completion(raw, receipt)
            if incomplete:
                receipt["status"] = "incomplete"
                # Retry only a known output-budget exhaustion, never filtering or
                # unknown terminations. Partial JSON is never applied.
                if exhausted and attempt < cfg.retries and payload[budget_key] < ceiling:
                    new_budget = min(ceiling, payload[budget_key] * 2)
                    receipt.update(
                        retry_reason="output_token_limit", next_max_output_tokens=new_budget
                    )
                    self.on_usage(receipt)
                    payload[budget_key] = new_budget
                    continue
                if exhausted:
                    message = (
                        f"Agent {phase} exhausted its {payload[budget_key]:,}-token output allowance "
                        "(including reasoning). No partial result was applied. "
                        "Increase agent.max_output_tokens/max_output_tokens_limit or available retries; "
                        "reported usage is saved in usage.json."
                    )
                else:
                    message = (
                        f"Agent {phase} did not complete (reason: {reason or 'unavailable'}). "
                        "No partial result was applied. Inspect the completion details in usage.json."
                    )
                receipt["error"] = message
                self.on_usage(receipt)
                raise ValueError(message)

            self.on_usage(receipt)  # persist usage even if validation fails below
            try:
                result = output_type.model_validate_json(text)
            except ValueError:
                receipt.update(
                    status="invalid_output",
                    error="Completed response failed the required JSON schema",
                )
                self.on_usage(receipt)
                raise ValueError(
                    "Completed agent response failed the required JSON schema; no partial result was applied"
                ) from None
            receipt["status"] = "completed"
            self.on_usage(receipt)
            write_json(Path(directory) / f"{phase}.json", result.model_dump())
            return result
        raise RuntimeError("Agent request failed")
