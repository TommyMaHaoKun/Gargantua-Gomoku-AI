"""Read-only download of verified champions from the current new training run."""
from pathlib import Path
import json
import subprocess
from .agents import LIBRARY, catalog, file_hash, CREATE_NO_WINDOW

HOST = 'root@your-training-server.example.com'
PORT = '19502'
REMOTE = '/root/autodl-tmp/gargantua_multi_20260911'


def sync():
    key = Path.home()/'.ssh/gargantua_training_20260910'
    options = ['-i', str(key), '-o', 'HostKeyAlias=[your-training-server.example.com]:11145',
               '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
    command = "import json,pathlib; r=pathlib.Path('"+REMOTE+"'); s=json.loads((r/'state.json').read_text()); a=[{'generation':p.parent.name,'result':json.loads(p.read_text())} for p in sorted((r/'arenas').glob('g*/result.json'))]; print(json.dumps({'champion':s['champion'],'arenas':[x for x in a if x['result'].get('internal_promote')]}))"
    import shlex
    result = subprocess.run(['ssh', '-p', PORT, *options, HOST, '/root/miniconda3/bin/python -c '+shlex.quote(command)],
                            text=True, encoding='utf-8', capture_output=True, timeout=45, creationflags=CREATE_NO_WINDOW)
    if result.returncode:
        raise RuntimeError('Cannot connect to the current training host: '+result.stderr.strip()[-250:])
    remote = json.loads(result.stdout)
    path = LIBRARY/'catalog.json'; data = json.loads(path.read_text(encoding='utf-8'))
    entries = {e['id']: e for e in data['models']}
    count = 0
    for record in remote['arenas']:
        generation, evidence = record['generation'], record['result']
        if len(generation) != 7 or generation[0] != 'g' or not generation[1:].isdigit():
            raise ValueError('Invalid generation identifier')
        digest = evidence['candidate_sha256']
        target = LIBRARY/'new_training'/generation/'model.bin'
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or file_hash(target) != digest:
            temp = target.with_suffix('.download')
            transfer = subprocess.run(['scp', '-P', PORT, *options, HOST+':'+REMOTE+'/models/'+generation+'/model.bin',str(temp)],
                                     capture_output=True, text=True, timeout=180, creationflags=CREATE_NO_WINDOW)
            if transfer.returncode:
                raise RuntimeError('Champion download failed: '+generation)
            if file_hash(temp) != digest:
                temp.unlink(); raise ValueError('Downloaded champion hash mismatch')
            temp.replace(target); count += 1
        (target.parent/'result.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
        identity = 'multi-'+generation
        if identity not in entries:
            entry = {'id':identity,'name':'New training '+generation.upper(), 'family':'katagomo',
                     'file':'new_training/'+generation+'/model.bin','sha256':digest,
                     'boards':[9,13,15,19,20],'trained_boards':[13,15,19,20], 'generation':int(generation[1:]),
                     'note':'Own trained weights; internal champion, not proven stronger than Public V1.0.',
                     'evidence':'new_training/'+generation+'/result.json'}
            data['models'].append(entry); entries[identity] = entry
    champion_id = 'multi-'+remote['champion']
    if champion_id not in entries:
        raise ValueError('Current champion has no matching promotion evidence')
    for entry in data['models']:
        if entry['family'] == 'katagomo':
            entry.pop('current_new',None); entry['name'] = entry['name'].replace(' / CURRENT','')
    entries[champion_id]['current_new'] = True; entries[champion_id]['name'] += ' / CURRENT'
    data['default'] = champion_id
    temp = path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
    return f"Synced {count} new file(s); current champion {remote['champion'].upper()}"


if __name__ == '__main__': print(sync())
