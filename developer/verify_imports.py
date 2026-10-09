"""Test import validation and initial GPU failure without touching real models."""
from pathlib import Path
import json
import shutil
import tempfile
from unittest.mock import patch
from . import agents


def main():
    original = agents.LIBRARY
    entries = agents.catalog()['models']
    with tempfile.TemporaryDirectory(prefix='gargantua-import-') as directory:
        private = Path(directory)
        with patch.object(agents, 'LIBRARY', private):
            legacy = next(e for e in entries if e.get('current_legacy'))
            imported = agents.import_model(original/legacy['file'])
            a = agents.load_agent(imported)
            assert a.model_label.startswith('Imported:')
            agents.register_import(imported)
            assert json.loads((private/'imports.json').read_text())[0]['id'] == imported['id']
            current = next(e for e in entries if e.get('current_new'))
            imported = agents.import_model(original/current['file'])
            a = agents.load_agent(imported);a.close()
            invalid = private/'broken.bin';invalid.write_bytes(b'invalid\n102\n')
            broken = agents.import_model(invalid)
            try:
                agents.load_agent(broken)
            except RuntimeError:
                pass
            else:
                raise AssertionError('Corrupt model was accepted')
            assert all(e['id'] != broken['id'] for e in json.loads((private/'imports.json').read_text()))
            # Imported architecture validation must not interpret arbitrary Python data.
            import torch
            bad = private/'invalid.pt';torch.save({'unexpected':'data'},bad)
            try:
                agents.import_model(bad)
            except ValueError:
                pass
            else:
                raise AssertionError('Invalid checkpoint was accepted')
    current=next(e for e in entries if e.get('current_new'))
    start = agents.NewAgent._start
    def fail_gpu(self, mode):
        if mode == 'opencl': raise OSError('Simulated unavailable GPU')
        return start(self, mode)
    with patch.object(agents.NewAgent, '_start', fail_gpu):
        agent = agents.NewAgent(current)
        assert agent.backend == 'CPU (Eigen)' and agent.fallback_reason
        agent.close()
    report={'passed':True,'checks':['legacy import and registration','new model import and inference','corrupt native model rejected','invalid checkpoint rejected','initial GPU failure recovered on real CPU engine']}
    (agents.ROOT/'build/developer/verification/import-report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()
