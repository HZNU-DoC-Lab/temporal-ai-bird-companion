"""Versioned numerical runtime policies, separate from scientific hyperparameters.

Legacy callers retain the original warning-only training behavior and existing
environment. A strict candidate is available to the isolated qualification
harness. Production strict training requires its passed, source/runtime-pinned
receipt. None of these policies promises bitwise equality across platforms.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
from typing import Any
from timing_geometry.qualification_paths import qualification_root_matches, qualified_source_matches

LEGACY_POLICY = 'legacy_warn_v1'
QUALIFICATION_POLICY = 'strict_qualification_v1'
STRICT_POLICY = 'strict_cuda_v1'
POLICIES = (LEGACY_POLICY, QUALIFICATION_POLICY, STRICT_POLICY)
STRICT_WORKSPACE = ':4096:8'
QUALIFIED_RUN = object()  # Never match a production receipt in the review checkout.
QUALIFICATION_VERSION = 'cuda-determinism-20261004-v1'
REQUIRED_SOURCE_FILES = (
    'src/timing_geometry/simulation/numerical_policy.py',
    'src/timing_geometry/simulation/training.py',
    'src/timing_geometry/simulation/models.py',
    'src/timing_geometry/simulation/task.py',
    'src/timing_geometry/seeding.py',
    'src/timing_geometry/config.py',
    'scripts/train_network.py',
    'scripts/evaluate_network.py',
    'src/timing_geometry/behaviour.py',
    'src/timing_geometry/events.py',
    'src/timing_geometry/geometry.py',
    'src/timing_geometry/preprocessing/neural.py',
    'scripts/alliance/qualify_cuda_determinism.py',
    'config/study.yaml',
)
_ACTIVE_STRICT_SETUP: dict[str, Any] | None = None
QUALIFICATION_CASES = {
    f'{architecture}_short_{family}': dict(
        case_id=f'{architecture}_short_{family}', architecture=architecture,
        control_family=family, seed_index=0,
        cell=dict(recurrence_depth=1, anchoring_probability=0.,
                  base_interval_seconds=.3, sequence_template='homogeneous'))
    for architecture in ('rate_rnn', 'gru', 'lstm')
    for family in ('primary', 'explicit_tempo')
}
QUALIFICATION_CASES['rate_rnn_long_fixed_tempo'] = dict(
    case_id='rate_rnn_long_fixed_tempo', architecture='rate_rnn',
    control_family='fixed_tempo', seed_index=0,
    cell=dict(recurrence_depth=8, anchoring_probability=0.,
              base_interval_seconds=12., sequence_template='homogeneous'))
QUALIFICATION_CASE_IDS = set(QUALIFICATION_CASES)
REPEAT_HASH_KEYS = {'model_state_sha256', 'normalized_output_sha256',
                    'training_values_sha256', 'geometry_sha256'}


class NumericalPolicyError(RuntimeError):
    """A runtime policy is unknown, conflicting, late, or not qualified."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def policy_source_hashes(root: Path | None = None) -> dict[str, str]:
    root = root or repository_root()
    try:
        return {name: file_sha256(root / name) for name in REQUIRED_SOURCE_FILES}
    except OSError as exc:
        raise NumericalPolicyError('Numerical policy source dependency is unavailable') from exc


def validate_qualification_receipt(path: str | Path | None,
                                   *, root: Path | None = None) -> dict[str, Any]:
    if path is None:
        raise NumericalPolicyError('Production strict policy requires a passed qualification receipt')
    receipt_path = Path(path)
    if not receipt_path.is_file():
        raise NumericalPolicyError('Numerical qualification receipt is missing')
    try:
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    except (ValueError, OSError) as exc:
        raise NumericalPolicyError('Numerical qualification receipt is unreadable') from exc
    if (receipt.get('status') != 'PASSED'
            or receipt.get('version') != QUALIFICATION_VERSION
            or receipt.get('qualified_policy') != STRICT_POLICY
            or receipt.get('candidate_policy') != QUALIFICATION_POLICY
            or not qualification_root_matches(receipt, receipt_path, (root or repository_root()).resolve())
            or receipt.get('strict_workspace_config') != STRICT_WORKSPACE):
        raise NumericalPolicyError('Receipt does not qualify this production strict policy/run')
    records = receipt.get('cases')
    if (not isinstance(records, list) or len(records) != 7
            or receipt.get('sources_unchanged') is not True or receipt.get('failures') != []
            or receipt.get('completed_worker_count') != 21 or receipt.get('expected_worker_count') != 21):
        raise NumericalPolicyError('Qualification receipt lacks the complete bounded CUDA case proof')
    observed_cases = set()
    for record in records:
        if not isinstance(record, dict):
            raise NumericalPolicyError('Qualification case evidence is malformed')
        case = record.get('case')
        if not isinstance(case, dict):
            raise NumericalPolicyError('Qualification case definition is missing')
        case_id = case.get('case_id')
        if case_id in observed_cases or case_id not in QUALIFICATION_CASE_IDS:
            raise NumericalPolicyError('Qualification case coverage changed')
        observed_cases.add(case_id)
        if case != QUALIFICATION_CASES[case_id]:
            raise NumericalPolicyError('Qualification architecture/family/long-interval case differs')
        repeat = record.get('strict_repeat', {})
        matches = repeat.get('exact_hash_matches', {})
        workers = record.get('workers', {})
        if (repeat.get('status') != 'PASSED' or repeat.get('same_environment_and_settings') is not True
                or not isinstance(matches, dict) or set(matches) != REPEAT_HASH_KEYS
                or any(value is not True for value in matches.values())
                or not isinstance(workers, dict) or set(workers) != {'strict_a', 'strict_b', 'legacy'}):
            raise NumericalPolicyError('Qualification strict repeat evidence did not pass')
        for label, worker in workers.items():
            expected_policy = LEGACY_POLICY if label == 'legacy' else QUALIFICATION_POLICY
            if not isinstance(worker, dict) or worker.get('status') != 'PASSED' or worker.get('policy') != expected_policy:
                raise NumericalPolicyError('Qualification worker proof is incomplete')
    recorded = receipt.get('source_sha256')
    if not isinstance(recorded, dict):
        raise NumericalPolicyError('Qualification source hashes are missing')
    current = policy_source_hashes(root)
    if any(not qualified_source_matches(receipt_path, (root or repository_root()).resolve(), name, recorded.get(name), value) for name, value in current.items()):
        raise NumericalPolicyError('Qualification is stale: numerical source hashes changed')
    runtime = receipt.get('runtime')
    if not isinstance(runtime, dict) or not isinstance(runtime.get('torch_version'), str):
        raise NumericalPolicyError('Qualification runtime versions are missing')
    if not isinstance(runtime.get('cuda_runtime_version'), str):
        raise NumericalPolicyError('Strict CUDA qualification requires a CUDA runtime version')
    if not isinstance(runtime.get('numpy_version'), str) or not isinstance(runtime.get('cudnn_version'), int):
        raise NumericalPolicyError('Qualification NumPy/cuDNN versions are missing')
    if not isinstance(runtime.get('driver_version'), str) or not isinstance(runtime.get('device'), dict):
        raise NumericalPolicyError('Qualification CUDA driver/device scope is missing')
    return receipt


def _strict_state_matches(torch: Any) -> bool:
    return bool(torch.are_deterministic_algorithms_enabled()
                and not torch.is_deterministic_algorithms_warn_only_enabled()
                and torch.backends.cudnn.deterministic
                and not torch.backends.cudnn.benchmark
                and not torch.backends.cuda.matmul.allow_tf32
                and torch.backends.cudnn.allow_tf32
                and torch.get_float32_matmul_precision() == 'highest')


def configure_numerical_policy(policy: str = LEGACY_POLICY, *,
                               receipt_path: str | Path | None = None,
                               torch_module: Any = None) -> dict[str, Any]:
    """Apply policy before seeds, CUDA queries, device allocation, or model builds.

    A second strict call (e.g. evaluation in a qualification child) is accepted
    only if this module already recorded matching pre-CUDA setup and all strict
    runtime settings remain intact. An externally initialized CUDA context is
    never silently reconfigured. Existing conflicting workspace values fail.
    """
    global _ACTIVE_STRICT_SETUP
    if policy not in POLICIES:
        raise NumericalPolicyError(f'Unknown numerical runtime policy: {policy}')
    strict = policy != LEGACY_POLICY
    receipt = validate_qualification_receipt(receipt_path) if policy == STRICT_POLICY else None
    torch = torch_module or sys.modules.get('torch')
    initialized = bool(torch is not None and torch.cuda.is_initialized())
    existing_workspace = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    if strict:
        if existing_workspace is not None and existing_workspace != STRICT_WORKSPACE:
            raise NumericalPolicyError('Existing CUBLAS_WORKSPACE_CONFIG conflicts with the pinned strict policy; not overwritten')
        if initialized and not (
                _ACTIVE_STRICT_SETUP is not None
                and _ACTIVE_STRICT_SETUP['policy_id'] == policy
                and existing_workspace == STRICT_WORKSPACE
                and _strict_state_matches(torch)):
            raise NumericalPolicyError('Strict numerical setup is too late: CUDA was initialized before this policy')
        if existing_workspace is None:
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = STRICT_WORKSPACE
    if torch is None:
        try:
            import torch
        except ImportError as exc:
            raise NumericalPolicyError('PyTorch is required to configure numerical runtime policy') from exc
    if receipt is not None:
        import numpy as np
        expected_runtime = receipt['runtime']
        if (str(torch.__version__) != expected_runtime['torch_version']
                or torch.version.cuda != expected_runtime['cuda_runtime_version']
                or str(np.__version__) != expected_runtime['numpy_version']
                or torch.backends.cudnn.version() != expected_runtime['cudnn_version']):
            raise NumericalPolicyError('Qualification is stale: PyTorch/CUDA/NumPy/cuDNN runtime changed')
    torch.use_deterministic_algorithms(True, warn_only=not strict)
    if strict:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # Pin the historical PyTorch default precision rather than introduce
        # an accuracy-oriented TF32 change as part of a determinism repair.
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
    else:
        # Do not retain a certificate if another call relaxed the enforcement.
        _ACTIVE_STRICT_SETUP = None
    metadata: dict[str, Any] = dict(
        schema_version='1.0', policy_id=policy,
        deterministic_algorithms=True, deterministic_warn_only=not strict,
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        workspace_environment_changed=strict and existing_workspace is None,
        setup_before_cuda_initialization=not initialized or bool(_ACTIVE_STRICT_SETUP),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        torch_version=str(torch.__version__), cuda_runtime_version=torch.version.cuda,
        reproducibility_scope='Seed-controlled legacy; bitwise reruns not certified' if not strict
        else 'Strict same-stack CUDA enforcement; bounded qualification, not cross-platform identity',
    )
    if receipt is not None:
        metadata.update(qualification_receipt=str(Path(receipt_path)),
                        qualification_receipt_sha256=file_sha256(Path(receipt_path)),
                        qualification_runtime=receipt['runtime'],
                        qualification_scope=receipt.get('scope', receipt.get('qualification_scope')))
    if strict:
        _ACTIVE_STRICT_SETUP = metadata.copy()
    return metadata


def cuda_driver_version() -> str:
    """Read only public driver metadata, never processes or environments."""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                text=True, capture_output=True, check=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise NumericalPolicyError('Cannot verify the qualified CUDA driver version') from exc
    versions = {line.strip() for line in result.stdout.splitlines() if line.strip()}
    if len(versions) != 1:
        raise NumericalPolicyError('CUDA driver metadata is ambiguous or absent')
    return versions.pop()


def runtime_fingerprint(torch_module: Any) -> dict[str, Any]:
    import numpy as np
    return dict(torch_version=str(torch_module.__version__),
                cuda_runtime_version=torch_module.version.cuda,
                numpy_version=str(np.__version__),
                cudnn_version=torch_module.backends.cudnn.version(),
                driver_version=cuda_driver_version())


def hardware_fingerprint(torch_module: Any, *, device: Any = 0) -> dict[str, Any]:
    """Caller must first configure the numerical policy before this CUDA call."""
    properties = torch_module.cuda.get_device_properties(device)
    return dict(gpu_name=properties.name,
                capability=[int(properties.major), int(properties.minor)],
                total_memory_bytes=int(properties.total_memory),
                multiprocessor_count=int(properties.multi_processor_count))


def record_runtime_device(metadata: dict[str, Any], device: Any, *,
                          torch_module: Any = None) -> dict[str, Any]:
    """Validate the qualified device after pre-CUDA setup, before computation."""
    torch = torch_module or sys.modules.get('torch')
    if torch is None:
        import torch
    metadata['device_type'] = str(device.type)
    if metadata.get('policy_id') == LEGACY_POLICY:
        return metadata  # Preserve legacy runtime behavior and avoid extra tools.
    if device.type != 'cuda':
        raise NumericalPolicyError('Strict CUDA policy requires an actual CUDA device')
    actual = hardware_fingerprint(torch, device=device)
    runtime = runtime_fingerprint(torch)
    if metadata['policy_id'] == STRICT_POLICY:
        qualified = metadata['qualification_runtime']
        if qualified['device'] != actual or qualified['driver_version'] != runtime['driver_version']:
            raise NumericalPolicyError('Qualified CUDA driver/device differs; requalification required')
    metadata.update(runtime_device=actual, driver_version=runtime['driver_version'],
                    runtime_fingerprint=runtime)
    return metadata


def configure_checkpoint_policy(checkpoint: dict[str, Any], *,
                                receipt_path: str | Path | None = None,
                                torch_module: Any = None) -> dict[str, Any]:
    """Strict checkpoints inherit their policy; old/legacy evaluation is unchanged."""
    policy_metadata = checkpoint.get('numerical_policy')
    if policy_metadata is None:
        return dict(policy_id=LEGACY_POLICY, application='Legacy evaluation runtime unchanged',
                    cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                    bitwise_reruns_certified=False)
    if not isinstance(policy_metadata, dict) or policy_metadata.get('policy_id') not in POLICIES:
        raise NumericalPolicyError('Checkpoint numerical policy is malformed or unknown')
    policy = policy_metadata['policy_id']
    if policy == LEGACY_POLICY:
        return dict(policy_id=LEGACY_POLICY, application='Legacy evaluation runtime unchanged',
                    training_policy=policy_metadata,
                    cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                    bitwise_reruns_certified=False)
    original_receipt = policy_metadata.get('qualification_receipt')
    selected_receipt = receipt_path or original_receipt
    if policy == STRICT_POLICY:
        if selected_receipt is None or file_sha256(Path(selected_receipt)) != policy_metadata.get('qualification_receipt_sha256'):
            raise NumericalPolicyError('Strict checkpoint evaluation requires its identical qualification receipt')
    return configure_numerical_policy(policy, receipt_path=selected_receipt,
                                      torch_module=torch_module)
