"""Export only the approved inference weights and required server runtime."""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile
import torch

root = Path(__file__).resolve().parents[1]
out = root/'build'/'server'
(out/'alphazero_training').mkdir(parents=True,exist_ok=True)
for name in ('__init__','play_agent','train_alphazero','tactical_solver','v3_search','training_audit'):
    shutil.copy2(root/'alphazero_training'/(name+'.py'),out/'alphazero_training'/(name+'.py'))
for name in ('server.py','benchmark_server.py'):
    shutil.copy2(root/'release'/name,out/name)
source = root/'alphazero_training'/'latest.pt'
checkpoint = torch.load(source,map_location='cpu',weights_only=False)
trimmed = {k:checkpoint[k] for k in ('config','best_model','iteration','format_version','model_version') if k in checkpoint}
torch.save(trimmed,out/'model.pt')
roundtrip = torch.load(out/'model.pt',map_location='cpu',weights_only=True)
assert all(torch.equal(tensor,roundtrip['best_model'][name]) for name,tensor in checkpoint['best_model'].items())
with tarfile.open(out/'server.tar.gz','w:gz') as archive:
    for path in list((out/'alphazero_training').glob('*.py'))+[out/'server.py',out/'benchmark_server.py',out/'model.pt']:
        archive.add(path,arcname=path.relative_to(out))
manifest = {'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'export_sha256':hashlib.sha256((out/'model.pt').read_bytes()).hexdigest(),
            'tensor_equality':'PASS','parameters_changed':False}
(out/'model-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(manifest))
