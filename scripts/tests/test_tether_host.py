# SPDX-License-Identifier: GPL-3.0-only
"""tether_host.py against a pretend SexOS: the stream is kept, auto and inbox commands go out."""
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HOST = Path(__file__).resolve().parents[1] / 'tether_host.py'


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class TetherHost(unittest.TestCase):
    def test_sweep_down(self):
        d = Path(tempfile.mkdtemp(prefix='tether-sweep-'))
        port = free_port()
        serve = subprocess.Popen([sys.executable, str(HOST), '--dir', str(d), 'serve', '--port', str(port), '--once', '--quiet', '--no-discovery', '--auto', ''],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for _ in range(100):
                try:
                    s = socket.create_connection(('127.0.0.1', port), timeout=1)
                    break
                except OSError:
                    time.sleep(0.05)
            else:
                self.fail('serve never listened')
            s.sendall(b'SEXOS-SWEEP 1 trial=7 shape=down ba=on replay=on up=0 down=10000\n' + b'x' * 5000)
            s.settimeout(5)
            got = b''
            while len(got) < 10000:
                part = s.recv(65536)
                if not part:
                    break
                got += part
            s.close()
            serve.wait(timeout=10)
            self.assertEqual(len(got), 10000)
            self.assertTrue(got.startswith(b'd 000000000 '))
            kept = next(d.glob('session-*.log')).read_bytes()
            self.assertIn(b'trial=7 shape=down', kept)
            self.assertNotIn(b'xxxx', kept)
            self.assertIn(b'sweep session ended after', kept)
        finally:
            serve.kill()

    def test_session(self):
        d = Path(tempfile.mkdtemp(prefix='tether-test-'))
        port = free_port()
        serve = subprocess.Popen([sys.executable, str(HOST), '--dir', str(d), 'serve', '--port', str(port), '--once', '--quiet', '--no-discovery', '--auto', 'hw;crashes'],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for _ in range(100):
                try:
                    s = socket.create_connection(('127.0.0.1', port), timeout=1)
                    break
                except OSError:
                    time.sleep(0.05)
            else:
                self.fail('serve never listened')
            got = []

            def pretend():
                s.settimeout(0.2)
                s.sendall(b'SEXOS-TETHER 1\n--- boot log head ---\n[hw.census] devices=3\n')
                buf = b''
                end = time.time() + 6
                while time.time() < end and len(got) < 3:
                    try:
                        buf += s.recv(256)
                    except socket.timeout:
                        continue
                    while b'\n' in buf:
                        line, buf = buf.split(b'\n', 1)
                        got.append(line)
                        s.sendall(b'remote> ' + line + b'\nok ' + line + b'\n')
            t = threading.Thread(target=pretend)
            t.start()
            for _ in range(100):
                if b'"connected": true' in (d / 'state.json').read_bytes() if (d / 'state.json').exists() else False:
                    break
                time.sleep(0.05)
            out = subprocess.run([sys.executable, str(HOST), '--dir', str(d), 'send', 'hw', 'wifi', '--wait', '2'], capture_output=True, text=True)
            t.join()
            s.close()
            serve.wait(10)
            self.assertEqual(got, [b'hw', b'crashes', b'hw wifi'])
            self.assertIn('ok hw wifi', out.stdout)
            log = (d / 'current.log').read_text()
            self.assertTrue(log.startswith('SEXOS-TETHER 1\n--- boot log head ---\n[hw.census] devices=3\n'), log)
            self.assertIn('remote> crashes\nok crashes\n', log)
            tail = subprocess.run([sys.executable, str(HOST), '--dir', str(d), 'tail', '-n', '1'], capture_output=True, text=True)
            self.assertEqual(tail.stdout.strip(), 'ok hw wifi')
        finally:
            serve.kill()

    def test_answers_searches_and_teaches_its_id(self):
        """The Mac's address changed: SexOS's FIND broadcast gets HERE back, and the first
        thing a connected SexOS is told is this computer's id (kept in the id file)."""
        d = Path(tempfile.mkdtemp(prefix='tether-find-'))
        idf = d / 'id'
        idf.write_text('3f9c0a1b2c3d4e5f\n')
        port = free_port()
        env = dict(os.environ, SEXOS_TETHER_ID_FILE=str(idf))
        serve = subprocess.Popen([sys.executable, str(HOST), '--dir', str(d), 'serve', '--port', str(port), '--once', '--quiet', '--auto', ''],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        try:
            u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            u.bind(('127.0.0.1', 0))
            u.settimeout(0.2)
            here = None
            for _ in range(50):
                u.sendto(b'SEXOS-TETHER-FIND 1 svc=app\n', ('127.0.0.1', 7176))  # not ours: no answer
                u.sendto(b'SEXOS-TETHER-FIND 1 svc=spindle\n', ('127.0.0.1', 7176))
                try:
                    here = u.recv(512)
                    break
                except socket.timeout:
                    continue
            u.close()
            self.assertIsNotNone(here, 'no answer to FIND')
            self.assertTrue(here.startswith(f'SEXOS-TETHER-HERE 1 svc=spindle port={port} id=3f9c0a1b2c3d4e5f'.encode()), here)
            s = socket.create_connection(('127.0.0.1', port), timeout=2)
            s.sendall(b'SEXOS-TETHER 1\n--- boot log head ---\n')
            s.settimeout(5)
            got = b''
            while b'\n' not in got:
                part = s.recv(256)
                if not part:
                    break
                got += part
            s.close()
            serve.wait(10)
            self.assertEqual(got.split(b'\n')[0], b'tether id 3f9c0a1b2c3d4e5f')
        finally:
            serve.kill()

    def test_find_parsing_and_id_file(self):
        sys.path.insert(0, str(HOST.parent))
        import tether_host as th
        self.assertEqual(th.parse_find(b'SEXOS-TETHER-FIND 1 svc=spindle\n'), 'spindle')
        self.assertIsNone(th.parse_find(b'SEXOS-TETHER-HERE 1 svc=spindle port=7177 id=ab'))
        self.assertIsNone(th.parse_find(b'SEXOS-TETHER-FIND 2 svc=spindle'))
        self.assertEqual(th.here_line('spindle', 7177, 'ab12', 'mac'), b'SEXOS-TETHER-HERE 1 svc=spindle port=7177 id=ab12 name=mac\n')
        f = Path(tempfile.mkdtemp(prefix='tether-id-')) / 'id'
        first = th.mac_id(f)
        self.assertRegex(first, r'^[0-9a-f]{16}$')
        self.assertEqual(th.mac_id(f), first)

    def test_hands(self):
        """keys / type / click become `silk` lines and wait for Spindle's answer."""
        d = Path(tempfile.mkdtemp(prefix='tether-hands-'))
        port = free_port()
        serve = subprocess.Popen([sys.executable, str(HOST), '--dir', str(d), 'serve', '--port', str(port), '--once', '--quiet', '--auto', ''],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for _ in range(100):
                try:
                    s = socket.create_connection(('127.0.0.1', port), timeout=1)
                    break
                except OSError:
                    time.sleep(0.05)
            else:
                self.fail('serve never listened')
            got = []

            def pretend():
                s.settimeout(0.2)
                s.sendall(b'SEXOS-TETHER 1\n')
                buf = b''
                end = time.time() + 10
                while time.time() < end and len(got) < 4:
                    try:
                        buf += s.recv(512)
                    except socket.timeout:
                        continue
                    while b'\n' in buf:
                        line, buf = buf.split(b'\n', 1)
                        if line.startswith(b'tether id '):
                            continue  # the host tells every new connection its id first
                        got.append(line)
                        kind = line.split()[1]
                        answer = {b'key': b'ok key', b'type': b'ok type', b'click': b'error button the screen is locked'}[kind]
                        s.sendall(b'remote> ' + line + b'\n' + answer + b'\n')
            t = threading.Thread(target=pretend)
            t.start()
            for _ in range(100):
                if b'"connected": true' in (d / 'state.json').read_bytes() if (d / 'state.json').exists() else False:
                    break
                time.sleep(0.05)
            run = lambda *a: subprocess.run([sys.executable, str(HOST), '--dir', str(d), *a, '--wait', '5'], capture_output=True, text=True)
            keys = run('keys', 'ctrl+t', 'f7')
            typed = run('type', 'a\\b', 'c', '--enter')
            click = run('click', '640', '400', '--button', 'right')
            t.join()
            s.close()
            serve.wait(10)
            self.assertEqual(got, [b'silk key ctrl+t f7', b'silk type a\\\\b c', b'silk key enter', b'silk click 640 400 right'])
            self.assertEqual((keys.returncode, typed.returncode, click.returncode), (0, 0, 1))
            self.assertIn('ok key', keys.stdout)
            self.assertIn('screen is locked', click.stdout)
        finally:
            serve.kill()

    def test_send_without_session(self):
        d = Path(tempfile.mkdtemp(prefix='tether-test-'))
        r = subprocess.run([sys.executable, str(HOST), '--dir', str(d), 'send', 'hw'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn('not connected', r.stderr)


if __name__ == '__main__':
    unittest.main()
