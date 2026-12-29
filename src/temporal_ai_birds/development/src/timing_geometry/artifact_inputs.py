"""Explicit native I/O boundary; scientific callers retain logical paths."""
import os
from pathlib import Path

def _active():
    return any(os.environ.get(key) not in (None,'','{}') for key in ('RESEARCH_ARTIFACT_COLLECTIONS','RESEARCH_ARTIFACT_FILES','RESEARCH_ARTIFACT_SOURCE_ROOT','RESEARCH_ARTIFACT_INPUT_ROOTS'))

def input_root(*values):
    if not _active():return Path(*values)
    from artifact_inputs import input_root as implementation
    return implementation(*values)

def input_path(value):
    if not _active():return Path(value)
    from artifact_inputs import input_path as implementation
    return implementation(value)

def input_glob(value,pattern,recursive=False):
    if not _active():return list(Path(value).rglob(pattern) if recursive else Path(value).glob(pattern))
    from artifact_inputs import input_glob as implementation
    return implementation(value,pattern,recursive)

def input_exists(value):
    if not _active():return Path(value).exists()
    from artifact_inputs import input_exists as implementation
    return implementation(value)

def input_is_dir(value):
    if not _active():return Path(value).is_dir()
    from artifact_inputs import input_is_dir as implementation
    return implementation(value)
