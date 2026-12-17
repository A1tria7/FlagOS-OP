"""CPU-only replay of the MLU590 archive and synthetic corruption tests."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile


SCRIPT = Path(__file__).resolve().parents[2] / 'ops/sdpa_math/script/e2e_vllm_c2_mlu590.py'
SPEC = importlib.util.spec_from_file_location('mlu590_c2', SCRIPT)
c2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(c2)
DIGEST = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()


class PublishedEvidenceTest(unittest.TestCase):
    def test_published_archive(self):
        reports = SCRIPT.parents[1] / 'reports'
        raw = (reports / c2.SUMMARY).read_bytes()
        summary = json.loads(raw)
        run = summary['run_id']
        archive = reports / 'c2_mlu590' / (run + '.zip')
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),
                         '9aadd19988ec9ca82e2e65976faac5a2e454c7d56c6a677ca6021291ca05377e')
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp)
            folder = Path(tmp) / run
            self.assertEqual((folder / c2.SUMMARY).read_bytes(), raw)
            self.assertEqual((folder / c2.SCRIPT_COPY).read_bytes(), SCRIPT.read_bytes())
            c2._verify(folder)
        self.assertEqual(summary['injection_hits'], {'baseline': 0, 'inject': 168})


def fake_run(mode, args, root, run_dir):
    folder = run_dir / mode
    folder.mkdir()
    (folder / 'sealed').touch()
    c2._json(folder / 'config.json', dict(vars(args), mode=mode, out=str(args.out)))
    injected = mode == 'inject'
    phases = ['correctness', 'warmup_0'] + [f'measured_{i}' for i in range(5)]
    results = [dict(phase=p, elapsed_s=1., prompt_token_ids=args.prompt_ids,
                    token_ids=[[1] * args.max_tokens]) for p in phases]
    c2._json(folder / 'result.json', dict(pid=100, correctness=results[0], warmups=results[1:2],
                                         measured=results[2:], median_s=1.))
    before = dict.fromkeys(c2._DISPATCH_KEYS, 'native')
    after = dict.fromkeys(c2._DISPATCH_KEYS, 'override') if injected else before
    for pid, kind in [(100, 'launcher'), (101, 'spawn_main'), (102, 'resource_tracker')]:
        shard = folder / f'aten_hits.{pid}'
        common = dict(pid=pid, run_id=run_dir.name, mode=mode)
        reg = dict(registered_by_script=injected, flagos_register_loaded=injected)
        rows = [dict(common, **reg, kind='registration_audit', phase='init', ppid=99,
                     script_sha256=DIGEST, launch_kind=kind, counter_file=str(shard),
                     before=before, after=after, counter_initialized=True),
                dict(common, phase='init', kind='installed')]
        count = 0
        if pid == 101:
            for phase in phases:
                for layer in range(24):
                    count += int(injected)
                    if not layer:
                        rows.append(dict(common, **reg, phase=phase, kind='worker_prefill_audit',
                                         dispatch_rows=after, a1_hits=count))
                    rows.append(dict(common, phase=phase, kind='prefill_math', sq=4, skv=4,
                                     hq=14, hkv=2, dtype='torch.float16', a1_delta=int(injected),
                                     file_delta=int(injected)))
        c2._json(shard, {c2.MATH_OP: count})
        (folder / f'events.{pid}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        source = dict(commit='synthetic', script_sha256=DIGEST)
        with patch.object(c2, '_source', return_value=source), patch.object(c2, '_run', fake_run), \
                patch.object(sys, 'argv', [str(SCRIPT), '--model', str(self.root), '--out', str(self.root)]), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(c2.main(), 0)
        self.folder = next(p for p in self.root.iterdir() if p.is_dir())
        self.base = self.folder / 'baseline'

    def test_replay_archive(self):
        with zipfile.ZipFile(self.folder.with_suffix('.zip')) as zf:
            self.assertIsNone(zf.testzip())
            zf.extractall(self.root / 'copy')
        copy = self.root / 'copy' / self.folder.name
        output = subprocess.check_output([sys.executable, str(SCRIPT), '--verify', str(copy)], text=True)
        self.assertIn('total=168', output)
        self.assertIn('total=0', output)
        summary = json.loads((copy / c2.SUMMARY).read_bytes())
        self.assertEqual(summary['baseline']['processes']['102']['launch_kind'], 'resource_tracker')
        self.assertEqual(len(summary['baseline']['count_shards']), 3)
        self.assertEqual(summary['business_phase_a1_hits']['inject']['warmup_0'], 24)

    def test_extra_zero_shard(self):
        c2._json(self.base / 'aten_hits.7873', {c2.MATH_OP: 0})
        with self.assertRaisesRegex(ValueError, 'PID mismatch'):
            c2._verify(self.folder)

    def test_nonzero_baseline(self):
        c2._json(self.base / 'aten_hits.102', {c2.MATH_OP: 1})
        with self.assertRaisesRegex(ValueError, 'raw data differs'):
            c2._verify(self.folder)
        runs = json.loads((self.folder / 'evidence.json').read_bytes())['runs']
        runs['baseline'] = c2._snapshot(self.folder, 'baseline', self.folder.name, DIGEST)
        checks, _ = c2._validate(runs, [[1, 5, 6, 7]], 1, 5, self.folder.name)
        self.assertFalse(checks['baseline_zero_injection'])

    def test_missing_event_file(self):
        (self.base / 'events.101.jsonl').unlink()
        with self.assertRaisesRegex(ValueError, 'PID mismatch'):
            c2._verify(self.folder)

    def test_foreign_run(self):
        p = self.base / 'events.101.jsonl'
        p.write_text(p.read_text().replace(self.folder.name, 'other_run', 1))
        with self.assertRaisesRegex(ValueError, 'wrong PID'):
            c2._verify(self.folder)

    def test_modified_collector(self):
        p = self.folder / c2.SCRIPT_COPY
        p.write_bytes(p.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'collector'):
            c2._verify(self.folder)

    def test_omitted_shard_list(self):
        p = self.folder / c2.SUMMARY
        summary = json.loads(p.read_bytes())
        del summary['baseline']['count_shards']
        c2._json(p, summary)
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            c2._verify(self.folder)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux collector')
    def test_writer_lock(self):
        folder = self.root / 'lock'
        folder.mkdir()
        with subprocess.Popen([sys.executable, '-c',
                               "import fcntl, sys; f=open(sys.argv[1], 'a'); "
                               "fcntl.flock(f, fcntl.LOCK_SH); print('locked', flush=True); input()",
                               str(folder / 'writers.lock')], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as child:
            try:
                self.assertEqual(child.stdout.readline().strip(), 'locked')
                with self.assertRaisesRegex(RuntimeError, 'still writing'):
                    c2._seal(folder, timeout=0)
                self.assertFalse((folder / 'sealed').exists())
            finally:
                child.communicate('\n', timeout=10)
        c2._seal(folder, timeout=1)
        self.assertTrue((folder / 'sealed').is_file())


if __name__ == '__main__':
    unittest.main()
