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
"""Registration hook of experimental Qwen3.8-Flash."""

from types import SimpleNamespace
from unittest import mock

import pytest

from vllm_torchtpu.models.qwen4_exp.experimental import hooks


def test_register_runtime_registers_runner_extensions():
    from vllm_torchtpu.compilation import tpu_compiler

    # The real register_compile_cache_key (it checks that each path exists)
    # on empty registries, restored afterwards.
    from vllm_torchtpu.spec_decode import proposer_registry

    with (
        mock.patch.dict(tpu_compiler._MODEL_CACHE_KEY_PATHS, clear=True),
        mock.patch.dict(tpu_compiler._MODEL_ENV_FACTORS, clear=True),
        mock.patch.object(tpu_compiler, "_COMPILE_HASH_COMPUTED", False),
        mock.patch.dict(proposer_registry._FACTORIES, clear=True),
        mock.patch(
            "vllm_torchtpu.models.qwen4_exp.experimental.runner.metadata."
            "_install_block_table_version"
        ) as block_table_version,
    ):
        hooks.register_runtime()
        paths = dict(tpu_compiler._MODEL_CACHE_KEY_PATHS)
        env_factors = dict(tpu_compiler._MODEL_ENV_FACTORS)
        draft_factories = dict(proposer_registry._FACTORIES)
    # The tier's MTP draft (the architecture register() names) is built by
    # this directory's proposer.
    assert draft_factories == {"Qwen4ExpMTP": hooks.make_draft_proposer}
    assert set(paths) == set(env_factors) == {"qwen4_exp"}
    folder = "vllm_torchtpu/models/qwen4_exp/experimental/"
    assert paths["qwen4_exp"] == (
        folder + "pool_layout.py",
        folder + "moe_decode.py",
        folder + "sample/candidate_sampling.py",
    )
    block_table_version.assert_called_once_with()
    # The registry calls env_factors(vllm_config).
    factors = env_factors["qwen4_exp"](None)
    assert {"model_plan", "model_plan_features"} <= set(factors)
    # The megakernel options are plan features, hashed with the rest.
    assert "VLLM_TPU_MK_DRAFT" in factors["model_plan_features"]


def _spec_config(draft_architecture: str) -> SimpleNamespace:
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_tensor_parallel_size=1,
            method="mtp",
            draft_model_config=SimpleNamespace(architecture=draft_architecture),
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1
        ),
    )


@pytest.mark.parametrize(
    ("draft_architecture", "folder"),
    [("Qwen4ExpMTP", True), ("Qwen3_5MTP", False)],
    ids=["tier-draft", "other-draft"],
)
def test_runner_builds_the_folder_proposer_for_the_mtp_draft(
    draft_architecture, folder
):
    """After the runner setup's registration, the runner's draft proposer
    selection (`build_draft_proposer`, the call in `TPUModelRunner`) builds
    this directory's proposer for the tier's MTP draft and the shared one for
    any other draft."""
    from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode import (
        eagle3 as folder_eagle3,
    )
    from vllm_torchtpu.spec_decode import eagle3 as shared_eagle3
    from vllm_torchtpu.spec_decode import proposer_registry

    runner = mock.MagicMock(
        _pcp_enabled=False, _mtp_enabled=True, _mtp_prefill_only=False
    )
    with (
        mock.patch.dict(proposer_registry._FACTORIES, clear=True),
        mock.patch("vllm_torchtpu.compilation.tpu_compiler.register_compile_cache_key"),
        mock.patch(
            "vllm_torchtpu.models.qwen4_exp.experimental.runner.metadata."
            "_install_block_table_version"
        ),
    ):
        hooks.register_runtime()
        drafter = proposer_registry.build_draft_proposer(
            runner, _spec_config(draft_architecture)
        )
    assert isinstance(drafter, shared_eagle3.Eagle3Proposer)
    assert isinstance(drafter, folder_eagle3.Eagle3Proposer) is folder
    assert drafter.runner is runner


def test_setup_binds_the_plan_then_registers_the_runtime():
    order = []
    with (
        mock.patch.object(
            hooks.plan, "bind", side_effect=lambda cfg: order.append(("bind", cfg))
        ),
        mock.patch.object(
            hooks, "register_runtime", side_effect=lambda: order.append("runtime")
        ),
    ):
        hooks.setup_runner("cfg")
    assert order == [("bind", "cfg"), "runtime"]


def test_setup_runs_first_in_the_runner_init():
    """The stock runner runs the registered setup before anything else."""
    from vllm_torchtpu.runner import model_adapters
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    order = []

    def setup(cfg):
        order.append("setup")
        raise _Stop

    cfg = mock.MagicMock()
    cfg.model_config.architecture = hooks.QWEN4_EXP_ARCHITECTURES[0]
    with (
        mock.patch.dict(model_adapters._FACTORIES),
        mock.patch.dict(model_adapters._SETUPS),
        pytest.raises(_Stop),
    ):
        model_adapters.register_model_adapter(
            hooks.QWEN4_EXP_ARCHITECTURES, hooks.make_adapter, setup=setup
        )
        TPUModelRunner(cfg, None, profiler_rank=0, profiler_world_size=1)
    assert order == ["setup"]


class _Stop(Exception):
    pass


@pytest.mark.parametrize(
    "arch", ["Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration"]
)
def test_plugin_load_wires_the_runner_setup_to_the_folder_proposer(arch):
    """Plugin load (the real `register_model_directories()` over the listed
    `MODEL_DIRECTORIES`, unpatched) installs the tier's config hook and runner
    setup; the runner's setup call (`run_model_setup`, the start of
    `TPUModelRunner.__init__`) registers this directory's proposer for the MTP
    draft only for a config with a model plan."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.compilation import tpu_compiler
    from vllm_torchtpu.models import register_model_directories
    from vllm_torchtpu.models.qwen4_exp import experimental
    from vllm_torchtpu.runner import model_adapters
    from vllm_torchtpu.spec_decode import proposer_registry

    def config(additional):
        return SimpleNamespace(
            model_config=SimpleNamespace(architecture=arch),
            additional_config=additional,
        )

    with (
        mock.patch.dict(ModelRegistry.models),
        mock.patch.dict(MODELS_CONFIG_MAP),
        mock.patch.dict(model_adapters._FACTORIES),
        mock.patch.dict(model_adapters._SETUPS),
        mock.patch.dict(proposer_registry._FACTORIES, clear=True),
        mock.patch.dict(tpu_compiler._MODEL_CACHE_KEY_PATHS, clear=True),
        mock.patch.dict(tpu_compiler._MODEL_ENV_FACTORS, clear=True),
        mock.patch.object(tpu_compiler, "_COMPILE_HASH_COMPUTED", False),
        mock.patch(
            "vllm_torchtpu.models.qwen4_exp.experimental.runner.metadata."
            "_install_block_table_version"
        ),
        mock.patch.object(hooks.plan, "bind") as bind,
    ):
        register_model_directories()
        assert MODELS_CONFIG_MAP[arch].__name__ == "TPUQwen4ExpConfigHook"
        assert model_adapters._SETUPS[arch] is experimental._setup_runner
        model_adapters.run_model_setup(config({}))
        without_plan = dict(proposer_registry._FACTORIES)
        with_plan = config({"model_plan": {"profile": "agentx-c32"}})
        model_adapters.run_model_setup(with_plan)
        bind.assert_called_once_with(with_plan)
        factories = dict(proposer_registry._FACTORIES)
    assert without_plan == {}
    assert factories == {"Qwen4ExpMTP": hooks.make_draft_proposer}
