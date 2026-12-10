# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for KV offload recall wait tracker and vllm.kv packing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from vllm_torchtpu.telemetry import vllm_hooks
from vllm_torchtpu.telemetry.recall_wait import (
    RECALL_OPT_IN_ARG_KEY,
    RECALL_TELEMETRY_PARAM_KEY,
    RequestRecallWaitTracker,
    attach_recall_telemetry,
    outermost_tier,
    pop_recall_telemetry_from_output,
    recall_payload_to_kv_entries,
)


def test_outermost_tier_follows_upstream_cache_hit_source_precedence():
    assert outermost_tier([]) is CacheHitSource.EXTERNAL_UNSPECIFIED
    assert outermost_tier([CacheHitSource.HOST]) is CacheHitSource.HOST
    assert (
        outermost_tier([CacheHitSource.HOST, CacheHitSource.P2P]) is CacheHitSource.P2P
    )
    assert (
        outermost_tier([CacheHitSource.DISK, CacheHitSource.HOST])
        is CacheHitSource.DISK
    )
    assert (
        outermost_tier([CacheHitSource.HOST, CacheHitSource.P2P, CacheHitSource.DISK])
        is CacheHitSource.DISK
    )
    # Upstream ranks EXTERNAL_UNSPECIFIED outermost so mixed unknown tiers
    # are never misattributed as a known tier.
    assert (
        outermost_tier([CacheHitSource.HOST, CacheHitSource.EXTERNAL_UNSPECIFIED])
        is CacheHitSource.EXTERNAL_UNSPECIFIED
    )


def test_recall_tracker_measures_load_and_blocked_windows_including_deferred():
    tracker = RequestRecallWaitTracker()

    # Request r1: deferred load (15ms defer + 5ms submit delay + 45ms load + 15ms echo).
    tracker.on_recall_matched("r1", now=100.000)
    tracker.on_recall_admitted("r1", now=100.015)
    tracker.record_hit_sources(
        "r1",
        {CacheHitSource.HOST: 512, CacheHitSource.DISK: 256},
    )
    tracker.on_load_submitted(
        job_id=10,
        req_id="r1",
        key_sources={"k0": ((CacheHitSource.HOST, 2), (CacheHitSource.DISK, 2))},
        now=100.020,
    )
    load_s = tracker.on_load_finished(job_id=10, req_id="r1", success=True, now=100.065)
    assert load_s == pytest.approx(0.045, rel=1e-6)
    assert tracker.has_awaiting_reschedule() is True

    # Next step schedules r1 -> closes blocked window (80 ms total).
    tracker.on_requests_scheduled({"r1": 128, "other": 64}, now=100.080)
    assert tracker.has_awaiting_reschedule() is False

    # Request r2: failed load terminating on error without rescheduling.
    # Even when hit sources were recorded at admission, a failed load must NOT
    # report attempted tokens as recalled in dram_tokens/p2p_tokens/ssd_tokens.
    tracker.record_hit_sources("r2", {CacheHitSource.P2P: 256, CacheHitSource.HOST: 64})
    tracker.on_load_submitted(
        job_id=11,
        req_id="r2",
        key_sources={"k1": ((CacheHitSource.P2P, 4),)},
        now=200.000,
    )
    load_r2 = tracker.on_load_finished(
        job_id=11, req_id="r2", success=False, now=200.120
    )
    assert load_r2 == pytest.approx(0.120, rel=1e-6)
    # Pop closes blocked window for failed load at finish time.
    p2 = tracker.pop_request_telemetry("r2", include_payload=True, now=200.150)
    assert p2 == {
        "recall_load_ms": 120.0,
        "recall_blocked_ms": 150.0,
        "recall_tier": "p2p",
        "recall_outcome": "failed",
    }

    # Drain load and blocked histograms (in seconds).
    assert tracker.drain_load_samples() == [
        ["disk", "ok", 0.045],
        ["p2p", "failed", 0.12],
    ]
    assert tracker.drain_blocked_samples() == [
        ["disk", "ok", 0.08],
        ["p2p", "failed", 0.15],
    ]
    assert tracker.drain_load_samples() == []
    assert tracker.drain_blocked_samples() == []

    # Per-request OTel payload for r1.
    p1 = tracker.pop_request_telemetry("r1", include_payload=True)
    assert p1 == {
        "recall_load_ms": 45.0,
        "recall_blocked_ms": 80.0,
        "recall_tier": "disk",
        "recall_outcome": "ok",
        "dram_tokens": 512,
        "ssd_tokens": 256,
    }
    assert tracker.pop_request_telemetry("r1", include_payload=True) is None


def test_recall_tracker_admit_without_lookup_timestamp_starts_at_admission():
    """Admitting without a prior lookup timestamp starts the blocked window at admit."""
    tracker = RequestRecallWaitTracker()

    tracker.on_recall_admitted("r-no-match", now=50.010)
    tracker.record_hit_sources("r-no-match", {CacheHitSource.HOST: 256})
    tracker.on_load_submitted(
        job_id=21,
        req_id="r-no-match",
        key_sources={"k": ((CacheHitSource.HOST, 2),)},
        now=50.030,
    )
    load_s = tracker.on_load_finished(
        job_id=21, req_id="r-no-match", success=True, now=50.055
    )
    assert load_s == pytest.approx(0.025, rel=1e-6)
    tracker.on_requests_scheduled({"r-no-match": 64}, now=50.070)

    assert tracker.drain_load_samples() == [["host", "ok", 0.025]]
    assert tracker.drain_blocked_samples() == [["host", "ok", 0.06]]
    assert tracker.pop_request_telemetry("r-no-match", include_payload=True) == {
        "recall_load_ms": 25.0,
        "recall_blocked_ms": 60.0,
        "recall_tier": "host",
        "recall_outcome": "ok",
        "dram_tokens": 256,
    }


def test_abort_during_inflight_load_leaves_no_orphans_or_evictions():
    """Late load completion after abort must not leak orphans or evict live records."""
    tracker = RequestRecallWaitTracker(max_requests=16_384)

    # Single abort during in-flight load.
    tracker.record_hit_sources("rA", {CacheHitSource.HOST: 1024})
    tracker.on_load_submitted(job_id=1, req_id="rA", now=0.0)
    assert tracker.pop_request_telemetry("rA", include_payload=True) is None
    tracker.on_load_finished(job_id=1, req_id="rA", success=True, now=0.050)
    assert len(tracker._completed) == 0
    assert tracker.has_awaiting_reschedule() is False

    # 16,384 aborted loads must never evict a live long-running request.
    tracker.record_hit_sources("long", {CacheHitSource.HOST: 4096})
    tracker.on_load_submitted(job_id=100, req_id="long", now=0.0)
    tracker.on_load_finished(job_id=100, req_id="long", success=True, now=0.010)
    tracker.on_requests_scheduled({"long": 64}, now=0.015)

    for i in range(1, 16_385):
        rid = f"ab{i}"
        tracker.on_load_submitted(job_id=1000 + i, req_id=rid, now=1.0)
        assert tracker.pop_request_telemetry(rid, include_payload=True) is None
        tracker.on_load_finished(job_id=1000 + i, req_id=rid, success=True, now=1.010)

    assert len(tracker._completed) == 1
    long_payload = tracker.pop_request_telemetry("long", include_payload=True)
    assert long_payload == {
        "recall_load_ms": 10.0,
        "recall_blocked_ms": 15.0,
        "recall_tier": "host",
        "recall_outcome": "ok",
        "dram_tokens": 4096,
    }
    assert len(tracker._completed) == 0


def test_preempted_reload_uses_job_key_sources_instead_of_stale_tier():
    """A preempted reload from HOST after an earlier DISK load records HOST on
    its per-load histogram sample, while the request span reports outermost DISK."""
    tracker = RequestRecallWaitTracker()

    # Load 1: DISK (200 ms load, 210 ms blocked).
    tracker.record_hit_sources("rB", {CacheHitSource.DISK: 2048})
    tracker.on_load_submitted(
        job_id=1,
        req_id="rB",
        key_sources={"k_disk": ((CacheHitSource.DISK, 4),)},
        now=0.0,
    )
    tracker.on_load_finished(job_id=1, req_id="rB", success=True, now=0.200)
    tracker.on_requests_scheduled({"rB": 64}, now=0.210)

    # Preempted reload: upstream skips get_external_cache_hit_sources(), so
    # _hit_sources still holds DISK, but key_sources says HOST.
    tracker.on_load_submitted(
        job_id=2,
        req_id="rB",
        key_sources={"k_host": ((CacheHitSource.HOST, 4),)},
        now=1.000,
    )
    tracker.on_load_finished(job_id=2, req_id="rB", success=True, now=1.002)
    tracker.on_requests_scheduled({"rB": 64}, now=1.008)

    assert tracker.drain_load_samples() == [
        ["disk", "ok", 0.2],
        ["host", "ok", 0.002],
    ]
    assert tracker.drain_blocked_samples() == [
        ["disk", "ok", 0.21],
        ["host", "ok", 0.008],
    ]
    assert tracker.pop_request_telemetry("rB", include_payload=True) == {
        "recall_load_ms": 202.0,
        "recall_blocked_ms": 218.0,
        "recall_tier": "disk",
        "recall_outcome": "ok",
        "ssd_tokens": 2048,
    }


def test_output_processor_strips_recall_and_packs_vllm_kv(monkeypatch):
    """Recall payload is stripped before orig_process and packed into `vllm.kv`."""
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    seen_kv_params: list[object] = []
    staged_attrs: list[dict[str, object]] = []

    class _FakeReqState:
        def __init__(self, req_id: str) -> None:
            self.request_id = req_id
            self.request_index = 0
            self.parent_req = None
            self.num_cached_tokens = 12
            self.is_prefilling = True
            self.stats = None
            self._tpu_facts = None

    class _FakeOutputProcessor:
        def __init__(self) -> None:
            self.request_states: dict[str, _FakeReqState] = {}
            self.tracing_enabled = True
            self.external_req_ids: dict[str, list[str]] = {}

        def add_request(self, request, *_args, **_kwargs) -> None:
            self.request_states[request.request_id] = _FakeReqState(request.request_id)

        def process_outputs(self, engine_core_outputs):
            for out in engine_core_outputs:
                seen_kv_params.append(out.kv_transfer_params)
                st = self.request_states.get(out.request_id)
                if st is not None:
                    st.is_prefilling = False
                    if out.finish_reason is not None:
                        self.do_tracing(out, st, None)
            return SimpleNamespace(request_outputs=[], reqs_to_abort=[])

        def do_tracing(self, engine_core_output, req_state, iteration_stats) -> None:
            del engine_core_output, req_state, iteration_stats
            attrs = vllm_hooks._SPAN_ATTRS.get()
            if attrs is not None:
                staged_attrs.append(dict(attrs))

        def abort_requests(self, request_ids, internal: bool) -> list[str]:
            del internal
            return list(request_ids)

    fake_req_cls = SimpleNamespace(get_prefix_cache_hit_limit=lambda _req: None)
    vllm_hooks._patch_output_processor(
        _FakeOutputProcessor, _FakeReqState, fake_req_cls, SimpleNamespace()
    )

    op = _FakeOutputProcessor()
    op._tpu_engine_facts = {0: "iid=eng_0;dp=0;bs=16"}

    orig_extra = {"custom": "keep"}
    sp = SimpleNamespace(extra_args=orig_extra)
    req = SimpleNamespace(
        request_id="r1",
        session_id=None,
        trace_headers={"x-agent-turn-id": "1"},
        sampling_params=sp,
    )
    op.add_request(req)
    # Opt-in marker set via copy so caller's original dict is not mutated.
    assert sp.extra_args == {"custom": "keep", RECALL_OPT_IN_ARG_KEY: 1}
    assert orig_extra == {"custom": "keep"}

    out_prefill = SimpleNamespace(
        request_id="r1",
        prefill_stats=SimpleNamespace(
            num_local_cached_tokens=4, num_external_cached_tokens=8
        ),
        kv_transfer_params=None,
        finish_reason=None,
    )
    out_finish = SimpleNamespace(
        request_id="r1",
        prefill_stats=None,
        kv_transfer_params=attach_recall_telemetry(
            {"do_remote_decode": True, "remote_host": "10.0.0.5"},
            {
                "recall_load_ms": 92.25,
                "recall_blocked_ms": 105.5,
                "recall_tier": "disk",
                "recall_outcome": "ok",
                "dram_tokens": 4,
                "ssd_tokens": 8,
            },
        ),
        finish_reason="stop",
    )
    op.process_outputs([out_prefill, out_finish])

    # Internal key stripped before orig_process; real P/D params preserved.
    assert seen_kv_params == [
        None,
        {"do_remote_decode": True, "remote_host": "10.0.0.5"},
    ]
    assert RECALL_TELEMETRY_PARAM_KEY not in (seen_kv_params[1] or {})

    # Recall fields packed directly into `vllm.kv`.
    assert len(staged_attrs) == 1
    kv = str(staged_attrs[0]["vllm.kv"])
    assert kv.startswith("v=1.0;")
    assert kv.endswith(";end")
    for expected in (
        "loc=4;ext=8",
        "ro=ok",
        "dt=4",
        "st=8",
        "rl=92.25",
        "rb=105.5",
        "rt=disk",
        "fr=stop",
    ):
        assert expected in kv


@pytest.mark.parametrize(
    ("flag", "tracing_enabled", "has_sp", "expect_opt_in"),
    [
        ("0", True, True, False),
        ("1", False, True, False),
        ("1", True, False, False),
        ("1", True, True, True),
    ],
)
def test_add_request_opt_in_gated_on_flag_tracing_and_sampling_params(
    monkeypatch, flag, tracing_enabled, has_sp, expect_opt_in
):
    """Add `_tpu_obs` only if flag==1, tracing_enabled, and sampling_params set."""
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", flag)

    class _FakeReqState:
        def __init__(self, req_id: str) -> None:
            self.request_id = req_id
            self.request_index = 0
            self.parent_req = None
            self.num_cached_tokens = 0
            self.is_prefilling = True
            self.stats = None
            self._tpu_facts = None

    class _FakeOP:
        def __init__(self) -> None:
            self.request_states: dict[str, _FakeReqState] = {}
            self.tracing_enabled = tracing_enabled
            self.external_req_ids: dict[str, list[str]] = {}

        def add_request(self, request, *_args, **_kwargs) -> None:
            self.request_states[request.request_id] = _FakeReqState(request.request_id)

        def process_outputs(self, engine_core_outputs):
            return engine_core_outputs

        def do_tracing(self, *_args):
            pass

        def abort_requests(self, request_ids, internal: bool) -> list[str]:
            del internal
            return list(request_ids)

    vllm_hooks._patch_output_processor(
        _FakeOP,
        _FakeReqState,
        SimpleNamespace(get_prefix_cache_hit_limit=lambda _r: None),
        SimpleNamespace(),
    )
    op = _FakeOP()
    sp = SimpleNamespace(extra_args=None) if has_sp else None
    req = SimpleNamespace(
        request_id="r-gate",
        session_id=None,
        trace_headers=None,
        sampling_params=sp,
    )
    op.add_request(req)
    if has_sp:
        assert sp is not None
        if expect_opt_in:
            assert sp.extra_args == {RECALL_OPT_IN_ARG_KEY: 1}
        else:
            assert sp.extra_args is None


def test_pop_recall_telemetry_and_kv_entry_edge_cases():
    out_none = SimpleNamespace(kv_transfer_params=None)
    assert pop_recall_telemetry_from_output(out_none) is None
    assert recall_payload_to_kv_entries(None) == {}

    entries = recall_payload_to_kv_entries(
        {
            "recall_load_ms": 0.0,
            "recall_blocked_ms": 12.5,
            "recall_tier": "p2p",
            "recall_outcome": "ok",
            "p2p_tokens": 256,
            "dram_tokens": 0,
            "ssd_tokens": True,
        }
    )
    assert entries == {
        "ro": "ok",
        "pt": 256,
        "rl": 0.0,
        "rb": 12.5,
        "rt": "p2p",
    }
    assert recall_payload_to_kv_entries(
        {
            "recall_load_ms": float("inf"),
            "recall_blocked_ms": float("nan"),
            "recall_outcome": "ok",
        }
    ) == {"ro": "ok"}
