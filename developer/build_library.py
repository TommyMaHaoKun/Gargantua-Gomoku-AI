"""Collect only stored champions; never promote a training candidate here."""
from pathlib import Path
import hashlib
import json
import tarfile
import torch

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / 'developer_models'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    LIBRARY.mkdir(exist_ok=True)
    entries = []
    originals = ROOT / 'alphazero_training'
    paths = sorted(originals.glob('champion_*.pt'))
    paths += [originals / n for n in ('final_i450_score0990.pt', 'latest_v1_i100.pt', 'latest_previous.pt', 'latest.pt')]
    paths += sorted((originals / 'champion_backups').glob('*.pt'))
    paths += sorted((originals / 'candidates').glob('latest_pre_*.pt'))
    paths += sorted(originals.glob('v3g_archive_*/provenance/approved_champion.pt'))
    seen = {}
    for p in paths:
        if not p.is_file():
            continue
        data = torch.load(p, map_location='cpu', weights_only=True)
        state = data['best_model']
        digest = hashlib.sha256()
        for key, tensor in sorted(state.items()):
            digest.update(key.encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        identity = digest.hexdigest()
        source = {'path': str(p.relative_to(ROOT)), 'sha256': sha(p), 'field': 'best_model'}
        if identity in seen:
            seen[identity]['sources'].append(source)
            if p.name == 'latest.pt':
                seen[identity]['current_legacy'] = True
                seen[identity]['name'] = 'Legacy current / Public V1.0 weights'
            continue
        name = p.stem.replace('champion_', 'Champion ').replace('_', ' ')
        entry = {'id': 'legacy-' + identity[:12], 'name': name, 'family': 'legacy',
                 'file': 'legacy/' + identity[:12] + '.pt', 'boards': [9, 13, 15, 19],
                 'trained_boards': [19], 'sources': [source], 'weights_sha256': identity,
                 'note': 'Stored best_model; historical scores are not comparable across protocols.',
                 'iteration': int(data.get('iteration', -1)), 'current_legacy': p.name == 'latest.pt'}
        if entry['current_legacy']:
            entry['name'] = 'Legacy current / Public V1.0 weights'
        target = LIBRARY / entry['file']; target.parent.mkdir(exist_ok=True)
        torch.save({'format': 'gargantua-developer-inference-v1', 'config': data['config'],
                    'best_model': state, 'iteration': entry['iteration'],
                    'model_version': str(data.get('model_version', 'historical'))}, target)
        entry['sha256'] = sha(target)
        seen[identity] = entry; entries.append(entry)

    promoted = {}
    archives = sorted((ROOT / 'output/training_multi_20260911').glob('backup_multi_*.tar.gz'))
    # One sequential scan per compressed archive; extract no untrusted paths.
    for archive in archives:
        with tarfile.open(archive, 'r|gz') as tar:
            for member in tar:
                parts = Path(member.name).parts
                if len(parts) == 3 and parts[0] == 'arenas' and parts[2] == 'result.json':
                    result = json.load(tar.extractfile(member))
                    if result.get('internal_promote'):
                        promoted[parts[1]] = result
                if len(parts) == 3 and parts[0] == 'models' and parts[2] == 'model.bin':
                    target = LIBRARY / 'new_training' / parts[1] / 'model.bin'
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(tar.extractfile(member).read())
    # Remote sync may have added newer verified arena records.
    for p in (LIBRARY / 'new_training').glob('g*/result.json'):
        result = json.loads(p.read_text())
        if result.get('internal_promote'):
            promoted[p.parent.name] = result
    for generation, result in sorted(promoted.items()):
        path = LIBRARY / 'new_training' / generation / 'model.bin'
        if not path.is_file():
            print('MISSING CHAMPION', generation); continue
        expected = result.get('candidate_sha256') or result.get('candidate_model_sha256')
        actual = sha(path)
        if expected and actual != expected:
            raise ValueError('Champion hash mismatch: ' + generation)
        (path.parent / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        entries.append({'id': 'multi-' + generation, 'name': 'New training ' + generation.upper(),
                        'family': 'katagomo', 'file': str(path.relative_to(LIBRARY)).replace('\\', '/'),
                        'sha256': actual, 'boards': [9, 13, 15, 19, 20], 'trained_boards': [13, 15, 19, 20],
                        'generation': int(generation[1:]), 'note': 'Own trained weights; internal champion, not proven stronger than Public V1.0.',
                        'evidence': str((path.parent / 'result.json').relative_to(LIBRARY)).replace('\\', '/')})
    # Keep archived candidates out of the user-facing champions folder.
    for p in (LIBRARY / 'new_training').glob('g*/model.bin'):
        if p.parent.name not in promoted:
            destination = ROOT / 'build/developer/archive_candidates' / p.parent.name / p.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            p.replace(destination)
            if not any(p.parent.iterdir()):
                p.parent.rmdir()
    new_entries = [e for e in entries if e['family'] == 'katagomo']
    if new_entries:
        latest = max(new_entries, key=lambda e: e['generation'])
        latest['current_new'] = True
        latest['name'] += ' / CURRENT'
    public = next(e for e in entries if e.get('current_legacy'))
    entries.insert(0, {'id': 'public-v1-native', 'name': 'Gargantua Public V1.0 / original engine',
                       'family': 'public', 'file': public['file'], 'sha256': public['sha256'],
                       'boards': [9, 13, 15, 19], 'trained_boards': [19],
                       'note': 'Original authenticated D3D11 GPU / CPU public engine.'})
    manifest = {'schema': 1, 'default': new_entries[-1]['id'] if new_entries else 'public-v1-native', 'models': entries}
    (LIBRARY / 'catalog.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'models': len(entries), 'new_champions': [e['id'] for e in new_entries]}, indent=2))


if __name__ == '__main__':
    main()
