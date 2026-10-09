import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from release import publish_champions as p


class Publisher(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.digest = hashlib.sha256(b'validated test inference weight').hexdigest()
        self.entry = {'id':'multi-g000140','generation':140,'family':'katagomo',
            'sha256':self.digest,'name':'test','boards':[19],'trained_boards':[19]}
        self.evidence = {'candidate_sha256':self.digest,'internal_promote':True,
            'games':512,'pairs':256,'visits_per_move':100,'score':.56,
            'ci95_pair_bootstrap':[.52,.60],'protocol_id':'19-only-256-pairs-100visits-v1',
            'evaluation_board_sizes':[19]}

    def tearDown(self):
        self.temp.cleanup()

    def test_gate_rejects_unproven_or_different_weights(self):
        p.gate(self.entry, self.evidence)
        for change in ({'score':.549},{'internal_promote':False},{'games':128},
                       {'ci95_pair_bootstrap':[.5,.6]}, {'candidate_sha256':'0'*64},
                       {'evaluation_board_sizes':[20]}):
            with self.assertRaises(ValueError):
                p.gate(self.entry, {**self.evidence, **change})

    def test_no_rollback_or_rewritten_identity(self):
        old = {**self.entry, 'id':'multi-g000136', 'generation':136}
        previous = {'default':self.entry['id'],'models':[self.entry,old]}
        with self.assertRaises(ValueError):
            p.merge_manifest(previous, {'default':old['id'],'models':[old]})
        with self.assertRaises(ValueError):
            p.merge_manifest(previous, {'default':self.entry['id'],
                'models':[{**self.entry,'sha256':'0'*64}]})

    def test_private_target_required(self):
        with patch.object(p,'gh',return_value=json.dumps({'isPrivate':False,'nameWithOwner':p.REPO})):
            with self.assertRaises(ValueError): p.private_guard()

    def test_publication_order_idempotence_and_interrupted_catalog_recovery(self):
        old = {**self.entry, 'id':'multi-g000136','generation':136,'sha256':'a'*64,'asset':'a'*64+'.bin'}
        item = {**self.entry,'asset':self.digest+'.bin'}
        previous = {'schema':1,'default':old['id'],'models':[old]}
        manifest = {'schema':1,'default':item['id'],'models':[old,item]}
        current = copy.deepcopy(previous)
        assets = [{'name':old['asset'],'id':1,'size':10,'digest':'sha256:'+old['sha256']},
                  {'name':'models.json','id':2,'size':200}]
        calls = []
        source = self.root/'source.bin'; source.write_bytes(b'validated test inference weight')
        fail = [True]

        def gh(*args):
            nonlocal current
            calls.append(args)
            file = Path(args[5]); name = file.name
            if name == 'models.json':
                assets[:] = [a for a in assets if a['name'] != name]
                if fail[0]:
                    fail[0] = False
                    raise RuntimeError('simulated interruption after delete')
                current = json.loads(file.read_text(encoding='utf-8'))
                assets.append({'name':name,'id':3,'size':file.stat().st_size})
            else:
                self.assertEqual(name, item['asset'])
                assets.append({'name':name,'id':4,'size':source.stat().st_size,'digest':'sha256:'+self.digest})
            return ''

        def read(url, *args):
            if '/releases/assets/' in url:
                return copy.deepcopy(current)
            return {'id':100,'tag_name':'v1.0','draft':False,'prerelease':False,'assets':copy.deepcopy(assets)}

        def merge(old_manifest, _):
            return copy.deepcopy(manifest), [] if old_manifest == manifest else [self.entry]

        with patch.object(p,'WORK',self.root), patch.object(p,'private_guard'), \
             patch.object(p,'sync_training'), patch.object(p.agents,'catalog',return_value={}), \
             patch.object(p.agents,'model_path',return_value=source), \
             patch.object(p,'merge_manifest',side_effect=merge), patch.object(p,'smoke',return_value={'passed':True}), \
             patch.object(p,'gh',side_effect=gh), patch.object(p.updates,'get_token',return_value='test'), \
             patch.object(p.updates,'read_json',side_effect=read):
            with self.assertRaises(RuntimeError): p.run(True)
            self.assertEqual(calls[0][5],self.root/item['asset'])
            self.assertNotIn('models.json',[a['name'] for a in assets])
            self.assertEqual(p.run(True)['status'],'published')
            before = len(calls)
            self.assertEqual(p.run(True)['status'],'up_to_date')
            self.assertEqual(len(calls),before)
            self.assertEqual(current,manifest)
            self.assertEqual(sum(Path(c[5]).suffix=='.bin' for c in calls),1)


if __name__ == '__main__': unittest.main()
