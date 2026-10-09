import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from training_dashboard import collect, server


class Dashboard(unittest.TestCase):
    def test_container_cpu_quota(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'cpu.max').write_text('2500000 100000')
            with patch.object(collect.os,'sched_getaffinity',return_value=set(range(208)),create=True):
                self.assertEqual(collect.cpu_quota(root),25)
                (root/'cpu.max').write_text('max 100000')
                self.assertEqual(collect.cpu_quota(root),208)

    def test_partial_json_and_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'partial';path.write_text('{"x":')
            self.assertIsNone(collect.read(path))
            path.write_text('old data\n'+json.dumps({'nsamp':128})+'\n')
            self.assertIn('128',collect.tail(path,20))
            self.assertEqual(collect.tail(Path(folder)/'missing'),'')

    def test_cached_snapshot_not_freshened_on_open(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder);data={'observed_at':123,'generation':12}
            (path/'last-snapshot.json').write_text(json.dumps(data))
            with patch.object(server,'CACHE',path):
                poller=server.Poller();out=poller.view()
                self.assertEqual(out['last_success'],123)
                self.assertEqual(out['data'],data)
                out['data']['generation']=999
                self.assertEqual(poller.data['generation'],12)
                self.assertGreater(poller.active_until,0)

    def test_no_snapshot_does_not_claim_connected(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(server,'CACHE',Path(folder)):
            p=server.Poller();self.assertIsNone(p.view()['data']);self.assertIsNone(p.last_success)


if __name__=='__main__':unittest.main()
