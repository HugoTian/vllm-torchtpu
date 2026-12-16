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
"""JAX-free TurboQuant KV-cache dtype names shared by platforms/ and layers/."""

from __future__ import annotations

# Suffix `_nc` denotes norm correction: rescaling reconstructed unit-sphere
# Lloyd-Max centroid vectors by `1 / ||k_centroids||_2` before applying `||k||_2`.
TURBOQUANT_KV_CACHE_DTYPES: tuple[str, ...] = (
    "turboquant_k8v4",
    "turboquant_4bit_nc",
    "turboquant_k3v4_nc",
    "turboquant_3bit_nc",
)

TURBOQUANT_3BIT_PRESETS: frozenset[str] = frozenset(
    ("turboquant_k3v4_nc", "turboquant_3bit_nc")
)


def is_turboquant_kv_cache_dtype(cache_dtype: object) -> bool:
    """Return whether `cache_dtype` is a supported TurboQuant KV-cache preset."""
    return (
        isinstance(cache_dtype, str)
        and cache_dtype.lower().strip() in TURBOQUANT_KV_CACHE_DTYPES
    )
