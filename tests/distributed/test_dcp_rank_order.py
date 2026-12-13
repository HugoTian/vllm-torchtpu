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
"""Tests for physical-device ordering of multi-host DCP and TP groups."""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace
from typing import cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_torchtpu.distributed import dcp_rank_order as order_mod
from vllm_torchtpu.distributed import mesh_utils
from vllm_torchtpu.distributed.pcp_rank_order import (
    pcp_topology_order,
    verify_pcp_topology_order,
)


def _parallel_config(
    *,
    tp: int = 32,
    dcp: int = 8,
    pp: int = 1,
    pcp: int = 1,
    enable_eplb: bool = False,
    enable_elastic_ep: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        tensor_parallel_size=tp,
        decode_context_parallel_size=dcp,
        pipeline_parallel_size=pp,
        prefill_context_parallel_size=pcp,
        enable_eplb=enable_eplb,
        enable_elastic_ep=enable_elastic_ep,
    )


def _model_config(*, use_mla: bool = False, is_moe: bool = True) -> SimpleNamespace:
    return SimpleNamespace(use_mla=use_mla, is_moe=is_moe)


def _scrambled_4x4x1_device_map() -> dict[int, int]:
    """Eight 4-device hosts (half-boards) ordered by arbitrary host IDs.

    Physical boards are contiguous 8-device blocks: 0..7, 8..15, 16..23, 24..31.
    Under default contiguous ranks [0..7], every DCP8 group pairs two hosts from
    different boards (for example ranks 0..3 on board 0 and 4..7 on board 2).
    """
    host_device_bases = [4, 20, 24, 0, 16, 8, 12, 28]
    return {
        host_idx * 4 + local: base + local
        for host_idx, base in enumerate(host_device_bases)
        for local in range(4)
    }


# --- build_device_ordered_dcp_groups ---------------------------------------


def test_groups_scrambled_half_board_hosts_into_single_board_dcp_blocks():
    rank_to_device = _scrambled_4x4x1_device_map()

    got = order_mod.build_device_ordered_dcp_groups(rank_to_device, dcp_size=8)

    assert got is not None
    assert set(got) == {"tp", "dcp"}
    assert got["dcp"] == [
        [0, 1, 2, 3, 12, 13, 14, 15],
        [20, 21, 22, 23, 24, 25, 26, 27],
        [16, 17, 18, 19, 4, 5, 6, 7],
        [8, 9, 10, 11, 28, 29, 30, 31],
    ]
    assert got["tp"] == [[r for group in got["dcp"] for r in group]]

    # Every DCP group stays inside one contiguous 8-device board block.
    for group in got["dcp"]:
        boards = {rank_to_device[r] // 8 for r in group}
        assert len(boards) == 1

    # Global rank 0 stays at tp_rank=0 and dcp_rank=0 (driver worker invariant).
    assert got["tp"][0][0] == 0
    assert got["dcp"][0][0] == 0

    # Every DCP group is a contiguous tp_rank slice so GQA KV heads stay aligned.
    tp_pos = {r: i for i, r in enumerate(got["tp"][0])}
    for group_idx, group in enumerate(got["dcp"]):
        assert [tp_pos[r] for r in group] == list(
            range(group_idx * 8, (group_idx + 1) * 8)
        )


def test_anchors_rank_zero_when_head_host_lands_on_non_zero_board():
    # Head host (ranks 0..3) sits on board 2 (devices 20..23), not board 0.
    host_device_bases = [20, 4, 24, 0, 16, 8, 12, 28]
    rank_to_device = {
        host_idx * 4 + local: base + local
        for host_idx, base in enumerate(host_device_bases)
        for local in range(4)
    }

    got = order_mod.build_device_ordered_dcp_groups(rank_to_device, dcp_size=8)

    assert got is not None
    assert got["tp"][0][0] == 0
    assert got["dcp"][0][0] == 0
    assert sorted(got["tp"][0]) == list(range(32))
    assert got["dcp"][0] == [0, 1, 2, 3, 16, 17, 18, 19]
    # Blocks rotate cyclically from board 2 -> 3 -> 0 -> 1.
    board_order = [rank_to_device[group[0]] // 8 for group in got["dcp"]]
    assert board_order == [2, 3, 0, 1]
    for group in got["dcp"]:
        assert len({rank_to_device[r] // 8 for r in group}) == 1


@pytest.mark.parametrize(
    "host_device_bases",
    [
        # Strictly ascending device order.
        [0, 4, 8, 12, 16, 20, 24, 28],
        # Two halves of board 0 swapped, and boards permuted, yet every default
        # DCP8 slice [8k..8k+7] already covers exactly one board.
        [20, 16, 4, 0, 8, 12, 28, 24],
    ],
)
def test_returns_none_when_default_dcp_groups_already_match_device_blocks(
    host_device_bases,
):
    rank_to_device = {
        host_idx * 4 + local: base + local
        for host_idx, base in enumerate(host_device_bases)
        for local in range(4)
    }

    assert order_mod.build_device_ordered_dcp_groups(rank_to_device, dcp_size=8) is None


def test_returns_none_when_all_ranks_report_same_device_id():
    # Simulates a CPU/fallback environment where every rank reports device 0.
    rank_to_device = {r: 0 for r in range(8)}
    assert order_mod.build_device_ordered_dcp_groups(rank_to_device, dcp_size=4) is None


def test_raises_on_partial_duplicate_device_ids():
    # Partial collisions indicate two workers bound to the same TPU device.
    rank_to_device = {0: 0, 1: 0, 2: 2, 3: 3}
    with pytest.raises(RuntimeError, match="Duplicate TPU global device IDs"):
        order_mod.build_device_ordered_dcp_groups(rank_to_device, dcp_size=2)


def test_raises_when_rank_map_is_incomplete():
    with pytest.raises(RuntimeError, match="cover ranks 0..world_size-1"):
        order_mod.build_device_ordered_dcp_groups({0: 0, 1: 1, 2: 2, 4: 3}, dcp_size=2)


def test_raises_when_dcp_does_not_divide_world_size():
    rank_to_device = {r: r for r in range(6)}
    with pytest.raises(RuntimeError, match="must divide"):
        order_mod.build_device_ordered_dcp_groups(rank_to_device, dcp_size=4)


# --- resolve_dcp_topology_order: scope gates -------------------------------


@pytest.mark.parametrize(
    "pc_kwargs,use_mla,local_world_size,dp_size",
    [
        ({"tp": 32, "dcp": 1}, False, 4, 1),  # DCP disabled
        ({"tp": 8, "dcp": 8}, False, 4, 1),  # Single DCP group covers all of TP
        ({"tp": 8, "dcp": 4}, False, 4, 2),  # Multi-engine DP
        ({"tp": 16, "dcp": 8, "pp": 2}, False, 4, 1),  # Pipeline parallel
        ({"tp": 16, "dcp": 8, "pcp": 2}, False, 4, 1),  # Prefill CP active
        ({"tp": 8, "dcp": 4}, False, 8, 1),  # Intra-host DCP (single host)
        ({"tp": 16, "dcp": 8}, False, 8, 1),  # Intra-host DCP (multi-host)
        ({"tp": 32, "dcp": 8}, True, 4, 1),  # MLA uses rank-aligned Pallas mesh
        ({"tp": 32, "dcp": 8, "enable_elastic_ep": True}, False, 4, 1),  # Elastic EP
    ],
)
def test_resolve_skips_out_of_scope_configs_without_collective(
    monkeypatch, pc_kwargs, use_mla, local_world_size, dp_size
):
    def _explode(*_args, **_kwargs):
        raise AssertionError("collective must not run for out-of-scope configs")

    monkeypatch.setattr(mesh_utils, "_collect_rank_to_device_id", _explode)

    got = order_mod.resolve_dcp_topology_order(
        _parallel_config(**pc_kwargs),
        model_config=_model_config(use_mla=use_mla),
        local_world_size=local_world_size,
        dp_size=dp_size,
    )
    assert got is None


def test_resolve_raises_when_world_size_disagrees_with_tp_size(monkeypatch):
    from vllm.distributed import parallel_state

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(world_size=16, cpu_group=object()),
    )

    with pytest.raises(RuntimeError, match="single-engine TP world"):
        order_mod.resolve_dcp_topology_order(
            _parallel_config(tp=32, dcp=8),
            model_config=_model_config(use_mla=False),
            local_world_size=4,
            dp_size=1,
        )


@pytest.mark.parametrize(
    "is_moe,enable_eplb,expected_axes",
    [
        (False, False, {"tp", "dcp"}),
        (True, False, {"tp", "dcp", "ep"}),
        (True, True, {"tp", "dcp", "ep", "eplb"}),
    ],
)
def test_resolve_gathers_device_ids_and_returns_board_order(
    monkeypatch, is_moe, enable_eplb, expected_axes
):
    from vllm.distributed import parallel_state

    rank_to_device = _scrambled_4x4x1_device_map()
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(world_size=32, cpu_group=object()),
    )
    monkeypatch.setattr(mesh_utils, "_get_current_global_rank", lambda: 0)
    monkeypatch.setattr(mesh_utils, "_get_tpu_global_device_id", lambda: 4)
    monkeypatch.setattr(
        mesh_utils,
        "_collect_rank_to_device_id",
        lambda _group, _rank, _dev: rank_to_device,
    )

    got = order_mod.resolve_dcp_topology_order(
        _parallel_config(tp=32, dcp=8, enable_eplb=enable_eplb),
        model_config=_model_config(use_mla=False, is_moe=is_moe),
        local_world_size=4,
        dp_size=1,
    )

    assert got is not None
    assert set(got) == expected_axes
    assert got["dcp"][0] == [0, 1, 2, 3, 12, 13, 14, 15]
    assert got["tp"][0][:8] == [0, 1, 2, 3, 12, 13, 14, 15]
    if is_moe:
        assert got["ep"] == got["tp"]
    if enable_eplb:
        assert got["eplb"] == got["tp"]


# --- dcp_topology_order_cache_key ------------------------------------------


@pytest.mark.parametrize(
    "tp_group_ranks,dcp_group_ranks,dcp_world_size,expected",
    [
        # Default arithmetic order -> None (compile cache key unchanged).
        ([[0, 1, 2, 3]], [[0, 1], [2, 3]], 2, None),
        # Multi-TP-group world (DP/PP/PCP > 1) -> None across every engine.
        ([[0, 1, 2, 3], [4, 5, 6, 7]], [[0, 1], [2, 3], [4, 5], [6, 7]], 2, None),
        # Reordered single-TP-group world -> identical slice-wide factor.
        (
            [[0, 2, 1, 3]],
            [[0, 2], [1, 3]],
            2,
            ((0, 2, 1, 3), ((0, 2), (1, 3)), None),
        ),
    ],
)
def test_cache_key_only_fires_for_reordered_single_engine_groups(
    monkeypatch, tp_group_ranks, dcp_group_ranks, dcp_world_size, expected
):
    from vllm_torchtpu.distributed import dcp as dcp_mod

    monkeypatch.setattr(order_mod, "_DEVICE_IDS_BY_ORDER", {})
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        dcp_mod,
        "get_tp_group_or_none",
        lambda: SimpleNamespace(group_ranks=tp_group_ranks),
    )
    monkeypatch.setattr(
        dcp_mod,
        "get_dcp_group",
        lambda: SimpleNamespace(group_ranks=dcp_group_ranks, world_size=dcp_world_size),
    )

    assert order_mod.dcp_topology_order_cache_key() == expected


# --- Real multi-process gloo integration test ------------------------------


def _gloo_dcp_order_worker(rank: int, init_file: str) -> None:
    """Run real vLLM model-parallel group init + collectives on 4 CPU ranks.

    Synthetic 4-host x 1-device world with scrambled device IDs:
      rank 0 -> dev 1 (board 0)
      rank 1 -> dev 3 (board 1)
      rank 2 -> dev 0 (board 0)
      rank 3 -> dev 2 (board 1)

    Without reordering, DCP2 pairs (0, 1) across boards 0 and 1.
    With reordering, DCP2 pairs (0, 2) on board 0 and (3, 1) on board 1, and
    TP4/EP4 order ranks as [0, 2, 3, 1] so rank 0 stays rank_in_group=0 and
    MoE expert ownership (ep_rank derived from tp_rank) matches ep_group.
    """
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        get_dcp_group,
        get_ep_group,
        get_tp_group,
        init_distributed_environment,
    )
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
    from vllm.platforms import current_platform

    # Run gloo collectives on CPU without needing a registered TPU backend.
    current_platform.is_out_of_tree = lambda: False

    device_by_rank = {0: 1, 1: 3, 2: 0, 3: 2}
    orig_get_dev = mesh_utils._get_tpu_global_device_id
    mesh_utils._get_tpu_global_device_id = lambda: device_by_rank[rank]
    try:
        init_distributed_environment(
            world_size=4,
            rank=rank,
            local_rank=0,
            distributed_init_method=f"file://{init_file}",
            backend="gloo",
        )
        orders = order_mod.resolve_dcp_topology_order(
            _parallel_config(tp=4, dcp=2),
            model_config=None,
            local_world_size=1,
            dp_size=1,
        )
        expected_tp = [0, 2, 3, 1]
        expected_orders = {
            "tp": [expected_tp],
            "dcp": [[0, 2], [3, 1]],
            "ep": [expected_tp],
        }
        assert orders == expected_orders, f"got {orders}, expected {expected_orders}"

        pc = ParallelConfig(
            tensor_parallel_size=4,
            decode_context_parallel_size=2,
            enable_expert_parallel=True,
        )
        # Minimal vLLM config namespace avoids TpuPlatform.check_and_update_config
        # probing for physical TPU devices on a CPU-only test runner.
        fake_vllm_config = SimpleNamespace(
            parallel_config=pc,
            model_config=None,
            engram_config=None,
        )
        with (
            set_current_vllm_config(cast(VllmConfig, fake_vllm_config)),
            pcp_topology_order(orders),
        ):
            ensure_model_parallel_initialized(
                tensor_model_parallel_size=4,
                pipeline_model_parallel_size=1,
                prefill_context_model_parallel_size=1,
                decode_context_model_parallel_size=2,
            )
        verify_pcp_topology_order(orders)

        tp_group = get_tp_group()
        dcp_group = get_dcp_group()
        ep_group = get_ep_group()

        assert tp_group.ranks == expected_tp
        assert tp_group.rank_in_group == expected_tp.index(rank)
        assert dist.get_process_group_ranks(tp_group.device_group) == expected_tp
        assert dist.get_process_group_ranks(tp_group.cpu_group) == expected_tp

        assert ep_group.ranks == expected_tp
        assert ep_group.rank_in_group == tp_group.rank_in_group
        assert dist.get_process_group_ranks(ep_group.device_group) == expected_tp
        assert dist.get_process_group_ranks(ep_group.cpu_group) == expected_tp

        # Expert weight loading derives ep_rank from tp_rank; ep_group must match.
        moe_pc = FusedMoEParallelConfig.make(
            tp_size_=4, pcp_size_=1, dp_size_=1, sp_size_=1, vllm_parallel_config=pc
        )
        assert moe_pc.ep_rank == ep_group.rank_in_group == tp_group.rank_in_group

        expected_dcp = [0, 2] if rank in (0, 2) else [3, 1]
        assert dcp_group.ranks == expected_dcp
        assert dcp_group.rank_in_group == expected_dcp.index(rank)
        assert dist.get_process_group_ranks(dcp_group.device_group) == expected_dcp
        assert dist.get_process_group_ranks(dcp_group.cpu_group) == expected_dcp

        # Real all-gather on tp, ep, and dcp must assemble slots in the
        # reordered sequence, matching rank_in_group.
        local = torch.tensor([rank], dtype=torch.int64)
        tp_out = torch.empty(4, dtype=torch.int64)
        dist.all_gather_into_tensor(tp_out, local, group=tp_group.device_group)
        assert tp_out.tolist() == expected_tp

        ep_out = torch.empty(4, dtype=torch.int64)
        dist.all_gather_into_tensor(ep_out, local, group=ep_group.device_group)
        assert ep_out.tolist() == expected_tp

        dcp_out = torch.empty(2, dtype=torch.int64)
        dist.all_gather_into_tensor(dcp_out, local, group=dcp_group.device_group)
        assert dcp_out.tolist() == expected_dcp

        # Every rank computes the identical slice-wide compile cache factor,
        # including physical device IDs in tp_rank order.
        assert order_mod.dcp_topology_order_cache_key() == (
            (0, 2, 3, 1),
            ((0, 2), (3, 1)),
            (1, 0, 2, 3),
        )
    finally:
        mesh_utils._get_tpu_global_device_id = orig_get_dev
        destroy_model_parallel()
        destroy_distributed_environment()


def test_real_gloo_group_init_and_collectives_preserve_reordered_ranks():
    fd, init_file = tempfile.mkstemp(prefix="dcp_rank_order_")
    os.close(fd)
    try:
        mp.spawn(_gloo_dcp_order_worker, args=(init_file,), nprocs=4, join=True)
    finally:
        if os.path.exists(init_file):
            os.remove(init_file)
