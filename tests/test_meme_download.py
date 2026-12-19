"""Tiny synthetic HTTP fixtures for dependency-free data acquisition."""
import hashlib
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from tools.download_meme_data import File, IntegrityError, download_file, image_references, read_job, destination_lock

PAYLOAD = b'Synthetic transfer payload, not a dataset sample.\n'*4


class Handler(BaseHTTPRequestHandler):
    ranges = []
    short_calls = 0

    def log_message(self, *args):
        pass

    def do_GET(self):
        value = self.headers.get('Range')
        Handler.ranges.append(value)
        if self.path == '/short' and Handler.short_calls == 0:
            Handler.short_calls += 1
            body, status, start = PAYLOAD[:17], 200, 0
        elif value and self.path != '/ignore-range':
            start = int(value.partition('=')[2].partition('-')[0])
            body, status = PAYLOAD[start:], 206
        else:
            body, status, start = PAYLOAD, 200, 0
        self.send_response(status)
        if status == 206:
            self.send_header('Content-Range', f'bytes {start}-{len(PAYLOAD)-1}/{len(PAYLOAD)}')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Downloads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = 'http://127.0.0.1:'+str(cls.server.server_port)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        temp_root = Path(__file__).resolve().parents[1]/'outputs/tmp_meme_download'
        temp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temp_root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        Handler.ranges = []
        Handler.short_calls = 0

    def item(self, route):
        return File('sample.bin', self.url+route, len(PAYLOAD), 'sha256', hashlib.sha256(PAYLOAD).hexdigest())

    def test_flat_config_and_exact_image_references(self):
        config = self.root/'job.yaml'
        config.write_text('dataset: mami\ndestination: /tmp/MAMI\nworkers: 2\ntimeout_seconds: 5\nretries: 1\n')
        self.assertEqual(read_job(config)['workers'], 2)
        blobs = {'train': b'{"img":"img/01234.png"}\n{"img":"img/12345.png"}\n',
                 'test': b'{"img":"img/12345.png"}\n{"img":"img/23456.png"}\n'}
        self.assertEqual(image_references(blobs, {'train': 2, 'test': 2}),
                         {'img/01234.png', 'img/12345.png', 'img/23456.png'})
        with self.assertRaises(ValueError):
            image_references(blobs, {'train': 3, 'test': 2})

    def test_resume_uses_correct_range_and_full_checksum(self):
        (self.root/'sample.bin.part').write_bytes(PAYLOAD[:31])
        updates = []
        download_file(self.item('/resume'), self.root, retries=0, progress=lambda p, n: updates.append(n))
        self.assertEqual(Handler.ranges, ['bytes=31-'])
        self.assertEqual((self.root/'sample.bin').read_bytes(), PAYLOAD)
        self.assertEqual(updates[-1], len(PAYLOAD))
        self.assertFalse((self.root/'sample.bin.part').exists())

    def test_ignored_range_restarts_instead_of_appending(self):
        (self.root/'sample.bin.part').write_bytes(PAYLOAD[:31])
        download_file(self.item('/ignore-range'), self.root, retries=0)
        self.assertEqual((self.root/'sample.bin').read_bytes(), PAYLOAD)

    def test_incomplete_response_retries_from_partial(self):
        download_file(self.item('/short'), self.root, retries=1)
        self.assertEqual(Handler.ranges, [None, 'bytes=17-'])
        self.assertEqual((self.root/'sample.bin').read_bytes(), PAYLOAD)

    def test_existing_mismatch_is_preserved_and_replaced_with_pinned_bytes(self):
        target = self.root/'sample.bin'
        target.write_bytes(PAYLOAD)
        self.assertEqual(download_file(self.item('/unused'), self.root, retries=0), 'already_present')
        self.assertEqual(Handler.ranges, [])
        target.write_bytes(b'x'*len(PAYLOAD))
        download_file(self.item('/replacement'), self.root, retries=0)
        self.assertEqual(target.read_bytes(), PAYLOAD)
        rejected = list((self.root/'.download_rejected').glob('*.rejected'))
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0].read_bytes(), b'x'*len(PAYLOAD))

    def test_full_length_corrupt_partial_restarts_without_invalid_range(self):
        (self.root/'sample.bin.part').write_bytes(b'\0'*len(PAYLOAD))
        download_file(self.item('/replacement'), self.root, retries=0)
        self.assertEqual(Handler.ranges, [None])
        self.assertEqual((self.root/'sample.bin').read_bytes(), PAYLOAD)
        rejected = list((self.root/'.download_rejected').glob('*.rejected'))
        self.assertEqual(rejected[0].read_bytes(), b'\0'*len(PAYLOAD))

    def test_disk_readback_catches_corruption_after_valid_network_bytes(self):
        original_sync = os.fsync
        def corrupt_after_sync(fd):
            original_sync(fd)
            # Mutate stored bytes after the writer has flushed its valid network data.
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, b'\0'*len(PAYLOAD))
        with patch('tools.download_meme_data.os.fsync', side_effect=corrupt_after_sync):
            with self.assertRaisesRegex(IntegrityError, 'Stored file checksum'):
                download_file(self.item('/disk-corruption'), self.root, retries=0)
        self.assertFalse((self.root/'sample.bin').exists())
        rejected = list((self.root/'.download_rejected').glob('*.rejected'))
        self.assertEqual(len(rejected), 1)

    def test_only_one_downloader_can_own_a_destination(self):
        with destination_lock(self.root):
            with self.assertRaisesRegex(RuntimeError, 'already owns'):
                with destination_lock(self.root):
                    self.fail('Concurrent destination ownership was accepted')
        with destination_lock(self.root):
            pass


if __name__ == '__main__':
    unittest.main()
