"""Verify real private GitHub download into isolated test storage."""
import json
import os
from pathlib import Path
import shutil
from unittest.mock import patch
from . import github_updates as u


def main():
    root = Path(__file__).resolve().parents[1]
    library = root/'build/authorized/live-update-test'; library.mkdir(parents=True,exist_ok=True)
    source = root/'dist/authorized/developer_models'
    catalog = json.loads((source/'catalog.json').read_text(encoding='utf-8'))
    selected = next(e for e in catalog['models'] if e['family']=='legacy')
    for entry in catalog['models']:
        destination = library/entry['file']; destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists() and entry['sha256'] != selected['sha256']:
            os.link(source/entry['file'],destination)
    (library/'catalog.json').write_text(json.dumps(catalog),encoding='utf-8')
    original = u.read_json
    def read(url,*args,**kwargs):
        if url.endswith('/releases/latest'):
            return next(r for r in original(u.API+'/releases',*args,**kwargs) if r['tag_name']=='v1.0')
        return original(url,*args,**kwargs)
    with patch.object(u,'LIBRARY',library),patch.object(u,'read_json',side_effect=read):
        message = u.sync()
    assert '1 个模型' in message, message
    data = json.loads((library/'catalog.json').read_text(encoding='utf-8'))
    current = next(e for e in data['models'] if e['id']==selected['id'])
    from .agents import file_hash
    assert file_hash(library/current['file']) == selected['sha256']
    # A separate disposable Windows credential, never modifying the real login.
    with patch.object(u,'TARGET',u.TARGET+'/test-only'):
        try:
            u.save_token('disposable-test-not-a-real-token')
            assert u.get_token() == 'disposable-test-not-a-real-token'
        finally:
            u.save_token('')
    report = {'passed':True,'private_asset_download':'SHA256 matches', 'models':len(data['models']),
              'credential_storage':'Windows write/read/delete passed', 'message':message}
    (root/'build/authorized/live-update-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
