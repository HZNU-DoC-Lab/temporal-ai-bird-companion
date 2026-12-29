"""Explicit, input-frozen relocation of an unchanged numerical qualification.

Only the source-root guard and its own reviewed guard-helper import may differ.
The original receipt, numerical code, parameters, runtime and device requirements
are retained. This helper cannot qualify another GPU or driver.
"""
import hashlib
import json
import os
from pathlib import Path

ENVIRONMENT_KEY='RESEARCH_QUALIFICATION_RELOCATION'
POLICY='src/timing_geometry/simulation/numerical_policy.py'
HELPER='src/timing_geometry/qualification_paths.py'
IMPORT='from timing_geometry.qualification_paths import qualification_root_matches, qualified_source_matches\n'
ROOT_BEFORE="receipt.get('qualified_run') != str((root or repository_root()).resolve())"
ROOT_AFTER='not qualification_root_matches(receipt, receipt_path, (root or repository_root()).resolve())'
SOURCE_BEFORE='recorded.get(name) != value for name, value in current.items()'
SOURCE_AFTER='not qualified_source_matches(receipt_path, (root or repository_root()).resolve(), name, recorded.get(name), value) for name, value in current.items()'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def original_policy(data):
    text=data.decode('utf-8')
    for value in (IMPORT,ROOT_AFTER,SOURCE_AFTER):
        if text.count(value)!=1:raise ValueError('Unexpected numerical policy adapter shape')
    return text.replace(IMPORT,'',1).replace(ROOT_AFTER,ROOT_BEFORE,1).replace(SOURCE_AFTER,SOURCE_BEFORE,1).encode('utf-8')


def verify_relocation(receipt_path,root,binding_path=None):
    root=Path(root).resolve();receipt_path=Path(receipt_path).resolve()
    binding_path=binding_path or os.environ.get(ENVIRONMENT_KEY)
    if not binding_path:raise ValueError('Explicit source relocation binding required')
    binding=json.loads(Path(binding_path).read_text())
    receipt=json.loads(receipt_path.read_text())
    if (binding.get('schema')!='qualified-source-relocation/1' or
        binding.get('original_root')!=receipt.get('qualified_run') or
        binding.get('actual_root')!=str(root) or binding.get('receipt_sha256')!=sha(receipt_path)):
        raise ValueError('Qualification root or receipt identity differs')
    if binding.get('helper_sha256')!=sha(root/HELPER):raise ValueError('Qualification helper identity differs')
    if binding.get('policy_sha256')!=sha(root/POLICY):raise ValueError('Adapted policy identity differs')
    recorded=receipt.get('source_sha256',{})
    if not recorded or POLICY not in recorded:raise ValueError('Original numerical source proof missing')
    hashes={}
    for name,expected in recorded.items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or '\\' in name:raise ValueError('Unsafe numerical source path')
        target=(root/path).resolve()
        if not target.is_relative_to(root):raise ValueError('Numerical source escapes release')
        current=sha(target);hashes[name]=current
        if name==POLICY:
            reconstructed=hashlib.sha256(original_policy(target.read_bytes())).hexdigest()
            if reconstructed!=expected:raise ValueError('Policy differs beyond reviewed root/hash guards')
        elif current!=expected:raise ValueError('Qualified numerical source changed: '+name)
    return dict(binding=binding,receipt=receipt,current_source_sha256=hashes)


def qualification_root_matches(receipt,receipt_path,root):
    if receipt.get('qualified_run')==str(Path(root).resolve()):return True
    try:return verify_relocation(receipt_path,root)['receipt']==receipt
    except (OSError,ValueError,KeyError):return False


def qualified_source_matches(receipt_path,root,name,expected,current):
    if current==expected:return True
    if name!=POLICY:return False
    try:return verify_relocation(receipt_path,root)['current_source_sha256'].get(name)==current
    except (OSError,ValueError,KeyError):return False
