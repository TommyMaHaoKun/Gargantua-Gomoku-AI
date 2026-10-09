"""Private build step run with the existing training Python environment."""
from pathlib import Path
import hashlib
import json
import struct
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'build'/'offline'
OUT.mkdir(parents=True,exist_ok=True)
source = ROOT/'alphazero_training'/'latest.pt'
checkpoint = torch.load(source,map_location='cpu',weights_only=False)
metadata = {k:checkpoint[k] for k in ('config','iteration','format_version','model_version') if k in checkpoint}
metadata['tensors'] = []
chunks = []
offset = 0
for name,tensor in checkpoint['best_model'].items():
    array = np.ascontiguousarray(tensor.detach().cpu().numpy())
    if array.dtype.str not in ('<f4','<i8'): raise ValueError('Unexpected checkpoint dtype')
    raw = array.tobytes()
    metadata['tensors'].append({'name':name,'shape':list(tensor.shape),'dtype':array.dtype.str,'offset':offset,'bytes':len(raw)})
    chunks.append(raw)
    offset += len(raw)
sys_path = str(ROOT)
import sys
sys.path.insert(0,sys_path)
from alphazero_training.train_alphazero import PolicyValueNet
torch.set_num_threads(1)
model = PolicyValueNet(19,metadata['config']['channels'],metadata['config']['residual_blocks'])
model.load_state_dict(checkpoint['best_model'])
model.eval()
fixture = torch.zeros((1,4,19,19))
fixture[0,0,9,9] = 1
fixture[0,2,9,9] = 1
with torch.inference_mode():
    policy,value = model(fixture)
metadata['reference_policy'] = policy[0].tolist()
metadata['reference_value'] = float(value[0])
header = json.dumps(metadata,separators=(',',':')).encode('utf-8')
payload = struct.pack('<I',len(header))+header+b''.join(chunks)
(OUT/'private-model.pack').write_bytes(payload)
manifest = {'source_checkpoint_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'packed_sha256':hashlib.sha256(payload).hexdigest(),'packed_bytes':len(payload),
            'weight_bytes':offset,'tensors':len(metadata['tensors'])}
(OUT/'model-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(manifest))
