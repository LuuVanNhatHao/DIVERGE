"""Seven tiny named file fixtures; ZIP handling only, no data/model execution."""
import io
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from diverge_meme import acquisition as a


HM = {name: ('fixture-'+name).encode() for name in
      ('train.jsonl', 'dev_unseen.jsonl', 'test_seen.jsonl', 'test_unseen.jsonl', 'img/00001.png')}
MAMI = {'MAMI_data.zip': b'original-archive-fixture',
        'annotations/data/test-00000-of-00001.parquet': b'annotation-fixture'}


def zip_bytes(entries, *, prefix='', compression=zipfile.ZIP_STORED):
    target = io.BytesIO()
    with zipfile.ZipFile(target, 'w', compression=compression) as archive:
        for name, value in entries.items(): archive.writestr(prefix+name, value)
    return target.getvalue()


class NestedAcquisitionTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT/'outputs/tmp_meme_nested'; parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=parent); self.folder = Path(self.temp.name).resolve()
        if not self.folder.is_relative_to(parent.resolve()): raise ValueError('Unsafe fixture cleanup root')
        self.addCleanup(self.temp.cleanup)
        self.archive = self.folder/'data_diverge.zip'; self.destination = self.folder/'data'

    def bundle(self, *, rooted=True, compression=zipfile.ZIP_STORED, hm=None, mami=None, force64=False):
        values = {'data_diverge/Hateful-Memes.zip': zip_bytes(HM if hm is None else hm,
                    prefix='Hateful-Memes/' if rooted else ''),
                  'data_diverge/MAMI.zip': zip_bytes(MAMI if mami is None else mami,
                    prefix='MAMI/' if rooted else '')}
        with zipfile.ZipFile(self.archive, 'w', compression=compression) as archive:
            for name, value in values.items():
                if force64:
                    with archive.open(name, 'w', force_zip64=True) as target: target.write(value)
                else: archive.writestr(name, value)

    def assert_originals(self, inventory):
        expected = {'Hateful-Memes/'+k: v for k, v in HM.items()}
        expected.update({'MAMI/'+k: v for k, v in MAMI.items()})
        self.assertEqual(set(inventory), set(expected))
        for name, value in expected.items(): self.assertEqual((self.destination/name).read_bytes(), value)
        self.assertTrue(self.archive.is_file())
        self.assertFalse(list(self.folder.glob('.nested-*')))
        self.assertFalse((self.destination/'Hateful-Memes.zip').exists())

    def test_stored_dataset_zips_use_direct_views(self):
        self.bundle()
        original = a.NamedTemporaryFile
        def no_nested_copy(*args, **kw):
            if kw.get('prefix') == '.nested-': raise AssertionError('Stored wrappers must not be duplicated')
            return original(*args, **kw)
        with patch.object(a, 'NamedTemporaryFile', side_effect=no_nested_copy):
            self.assert_originals(a.extract_selected(self.archive, self.destination))

    def test_flat_inner_archives_get_their_dataset_from_wrapper_name(self):
        self.bundle(rooted=False)
        self.assert_originals(a.extract_selected(self.archive, self.destination))

    def test_compressed_wrappers_stage_and_clean_owned_files(self):
        self.bundle(compression=zipfile.ZIP_DEFLATED)
        original = a.NamedTemporaryFile; staged = []
        def observed(*args, **kw):
            handle = original(*args, **kw)
            if kw.get('prefix') == '.nested-': staged.append(Path(handle.name))
            return handle
        with patch.object(a, 'NamedTemporaryFile', side_effect=observed):
            self.assert_originals(a.extract_selected(self.archive, self.destination))
        self.assertEqual(len(staged), 2); self.assertTrue(all(not p.exists() for p in staged))

    def test_small_zip64_local_headers_are_supported(self):
        self.bundle(force64=True)
        self.assert_originals(a.extract_selected(self.archive, self.destination))

    def test_nested_traversal_is_rejected_before_dataset_writes(self):
        self.bundle(hm={**HM, '../escape.txt': b'forbidden'}, compression=zipfile.ZIP_DEFLATED)
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            a.extract_selected(self.archive, self.destination)
        self.assertFalse(self.destination.exists()); self.assertFalse(list(self.folder.glob('.nested-*')))

    def test_duplicate_destinations_across_layouts_are_rejected(self):
        self.bundle()
        with zipfile.ZipFile(self.archive, 'a') as archive:
            archive.writestr('Hateful-Memes/train.jsonl', b'conflicting-direct-file')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            a.extract_selected(self.archive, self.destination)
        self.assertFalse(self.destination.exists())

    def test_symlink_wrapper_cannot_be_opened_as_a_dataset(self):
        info = zipfile.ZipInfo('data_diverge/Hateful-Memes.zip')
        info.create_system = 3; info.external_attr = (stat.S_IFLNK | 0o777) << 16
        with zipfile.ZipFile(self.archive, 'w') as archive: archive.writestr(info, b'outside-target')
        with self.assertRaisesRegex(ValueError, 'regular'):
            a.extract_selected(self.archive, self.destination)
        self.assertFalse(self.destination.exists())

    def test_resume_keeps_differing_existing_data_and_original_bundle(self):
        self.bundle(); a.extract_selected(self.archive, self.destination)
        existing = self.destination/'Hateful-Memes/train.jsonl'; existing.write_bytes(b'existing-user-data')
        before = self.archive.read_bytes()
        with self.assertRaisesRegex(ValueError, 'preserved'):
            a.extract_selected(self.archive, self.destination)
        self.assertEqual(existing.read_bytes(), b'existing-user-data')
        self.assertEqual(self.archive.read_bytes(), before)
        self.assertFalse(list(self.destination.rglob('*.part')))

    def test_view_bounds_and_parent_lifetime(self):
        parent = io.BytesIO(b'prefixVALUEsuffix')
        with a.StoredMemberView(parent, 6, 5) as view:
            self.assertEqual(view.read(), b'VALUE'); self.assertEqual(view.read(10), b'')
            view.seek(-2, 2); self.assertEqual(view.read(10), b'UE')
            with self.assertRaises(ValueError): view.seek(-1)
            with self.assertRaises(ValueError): view.seek(6)
        self.assertFalse(parent.closed)
        with self.assertRaises(ValueError): view.read(1)
        with self.assertRaises(ValueError): a.StoredMemberView(parent, 6, 9999)

    def test_missing_inputs_name_the_exact_path_and_do_not_extract(self):
        self.bundle(mami={'MAMI_data.zip': b'fixture'})
        with self.assertRaisesRegex(ValueError, 'MAMI/annotations/data/test-00000-of-00001.parquet'):
            a.extract_selected(self.archive, self.destination)
        self.assertFalse(self.destination.exists()); self.assertTrue(self.archive.is_file())

    def test_inner_member_crc_is_checked_before_installation(self):
        payload = bytearray(zip_bytes(HM))
        offset = payload.find(HM['train.jsonl']); self.assertGreater(offset, 0); payload[offset] ^= 1
        with zipfile.ZipFile(self.archive, 'w') as archive:
            archive.writestr('data_diverge/Hateful-Memes.zip', bytes(payload))
            archive.writestr('data_diverge/MAMI.zip', zip_bytes(MAMI))
        with self.assertRaises(zipfile.BadZipFile): a.extract_selected(self.archive, self.destination)
        self.assertFalse((self.destination/'Hateful-Memes/train.jsonl').exists())
        self.assertFalse(list(self.destination.rglob('*.part')))
        self.assertTrue(self.archive.is_file())


if __name__ == '__main__': unittest.main()
