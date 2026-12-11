"""Download pinned snapshot and verify archives before any extraction."""
import argparse
import hashlib
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

p = argparse.ArgumentParser()
p.add_argument('--output', default='data/raw')
p.add_argument('--revision', default='main')
a = p.parse_args()
repo = 'JieJayZheng/HierRTL'
sha = HfApi().dataset_info(repo, revision=a.revision).sha
path = Path(snapshot_download(repo, repo_type='dataset', revision=sha, local_dir=a.output,
    allow_patterns=['README.md', 'SHA256SUMS', 'ppa_slack.tar.gz', 'region_ranking.tar.gz']))
checks = {}
for line in (path / 'SHA256SUMS').read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    checks[name.lstrip('*').removeprefix('./')] = digest
for name in ['ppa_slack.tar.gz', 'region_ranking.tar.gz']:
    digest = hashlib.sha256()
    with (path / name).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): digest.update(block)
    if digest.hexdigest() != checks[name]: raise RuntimeError(f'Checksum mismatch: {name}')
(path / 'REVISION').write_text(sha + '\n')
print(f'Verified dataset at {path}; revision {sha}')
