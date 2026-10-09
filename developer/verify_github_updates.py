"""Transactional update and authentication boundary regression tests."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.request
from . import github_updates as u


class Updates(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.data = b'new model'; self.digest = hashlib.sha256(self.data).hexdigest()
        self.name = self.digest+'.bin'
        self.entry = {'id':'new-1','name':'New champion','family':'katagomo','boards':[19],
                      'sha256':self.digest, 'asset':self.name}
        self.manifest = {'schema':1,'default':'new-1','models':[self.entry]}
        self.asset = {'name':self.name,'id':123,'size':len(self.data)}
        self.release = {'tag_name':'models-1','assets':[self.asset,{'id':124,'name':'models.json'}]}
        self.original = {'schema':1,'default':'old','models':[{'id':'old','name':'Old',
            'file':'old.bin','family':'katagomo','sha256':hashlib.sha256(b'old').hexdigest(),'boards':[19]}]}
        (self.root/'old.bin').write_bytes(b'old')
        (self.root/'catalog.json').write_text(json.dumps(self.original))
        (self.root/'imports.json').write_text('[]')
        self.patches = [patch.object(u,'LIBRARY',self.root),patch.object(u,'get_token',return_value='fake-test'),
            patch.object(u,'read_json',side_effect=lambda url,*a:self.release if url.endswith('/latest') else self.manifest),
            patch.object(u,'request',side_effect=lambda *a:io.BytesIO(self.data))]
        for p in self.patches:p.start()

    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()

    def test_update_preserves_history_imports_and_active_file(self):
        result = u.sync(); self.assertIn('1 个模型',result)
        catalog = json.loads((self.root/'catalog.json').read_text())
        self.assertEqual(catalog['default'],'new-1')
        self.assertEqual(len(catalog['models']),2)
        self.assertEqual((self.root/'old.bin').read_bytes(),b'old')
        self.assertEqual((self.root/'imports.json').read_text(),'[]')
        with patch.object(u,'request',side_effect=AssertionError('Duplicate download')):
            self.assertIn('已是最新',u.sync())

    def test_bad_hash_does_not_commit(self):
        self.data = b'BAD model'
        self.assertIn('更新未完成',u.sync())
        self.assertEqual(json.loads((self.root/'catalog.json').read_text()),self.original)
        self.assertFalse(list(self.root.rglob('*.part')))

    def test_missing_asset_and_traversal_rejected(self):
        self.entry['asset']='../../escape.bin'
        self.assertIn('更新未完成',u.sync())
        self.assertEqual(json.loads((self.root/'catalog.json').read_text()),self.original)

    def test_no_auth_and_offline_keep_existing_models(self):
        with patch.object(u,'get_token',return_value=None):
            self.assertIn('离线可用',u.sync())
        with patch.object(u,'read_json',side_effect=OSError('offline')):
            self.assertIn('继续使用本地模型',u.sync())
        self.assertEqual(json.loads((self.root/'catalog.json').read_text()),self.original)

    def test_incomplete_transfer(self):
        self.asset['size'] += 1
        self.assertIn('更新未完成',u.sync())
        self.assertEqual(json.loads((self.root/'catalog.json').read_text()),self.original)

    def test_duplicate_id_rejected(self):
        self.manifest['models'].append(copy.deepcopy(self.entry))
        self.assertIn('更新未完成',u.sync())

    def test_redirect_strips_token(self):
        request = urllib.request.Request(u.API+'/releases/assets/123',headers={'Authorization':'Bearer fake'})
        redirected = u.SafeRedirect().redirect_request(request,None,302,'redirect',{},'https://release-assets.githubusercontent.com/test')
        self.assertIsNone(redirected.get_header('Authorization'))
        with self.assertRaises(ValueError):
            u.SafeRedirect().redirect_request(request,None,302,'redirect',{},'https://evil.example/test')


if __name__ == '__main__':
    unittest.main()
