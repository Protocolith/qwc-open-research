# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""API Server semantic version — single source for HTTP responses and tests.

Keep in sync with [project].version in repository root pyproject.toml
and specs/qwc_api_contract.yaml api_server_semver.
Embedded QWC compute core has its own semver (CMake, neozork.qwc.version, src/python/pyproject.toml,
qwc_api_contract.core_version_semver) — scripts/ci/check_versions.py keeps both groups in sync.
"""

API_SERVER_SEMVER = "1.13.1"
