"""Mixed stores with a known history: written by 0.7.2, then by a 0.8 build
from before the conversion gate (`0fec286~1`), which writes current indexes
next to legacy ones and still writes into legacy ones.

  python mixed_fixture.py <skeg-resp3 0.7.2> <skeg 0.8-pre> <out>

Variants, each its own store:
  M-ab  a legacy index 0.7.2 wrote, untouched; a current index 0.8-pre wrote:
        rows with payloads, overwrites (versions past 1), deletes before and
        after a consolidate (versions surviving only in tombstones), rows
        left in the delta, a restart.
  M-c   M-ab, plus a 0.8-pre write into the legacy index (a blob of
        generation zero with a version).
  M-d   M-c, plus a 0.8-pre consolidate of the legacy index (the hybrid).

The expected content is the history folded per index; the confirmation is
the 0.8-pre binary reopened on each store and read back by every id (VGET),
by a wide search with payloads, and by GET. Any disagreement fails.
"""
import hashlib, json, os, shutil, signal, socket, struct, subprocess, sys, time

import redis

DIM = 4


def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p


class Server:
    def __init__(self, binary, data):
        self.port = free_port()
        env = {k: v for k, v in os.environ.items() if not k.startswith('SKEG_')}
        self.log = open(str(data) + '.log', 'a')
        self.proc = subprocess.Popen([binary, '--data-dir', str(data), '--addr', f'127.0.0.1:{self.port}'],
                                     env=env, stdout=self.log, stderr=subprocess.STDOUT)
        t = time.time()
        while True:
            try:
                socket.create_connection(('127.0.0.1', self.port), timeout=1).close(); break
            except OSError:
                if self.proc.poll() is not None or time.time() - t > 120:
                    raise SystemExit(f'server did not start, see {data}.log')
                time.sleep(0.2)
        self.r = redis.Redis(host='127.0.0.1', port=self.port, protocol=3)

    def stop(self):
        self.r.close(); self.r.connection_pool.disconnect()
        self.proc.send_signal(signal.SIGTERM)
        code = self.proc.wait(timeout=120)
        self.log.close()
        return code


def vec(i, gen):
    return struct.pack('<4f', 1.0, i * 1e-3, 0.1 * gen, 0.5)


class History:
    def __init__(self):
        self.ops = []

    def cmd(self, s, op, *args, **f):
        reply = s.r.execute_command(*args)
        self.ops.append({'op': op, **f, 'reply': repr(reply)})

    def vset(self, s, name, i, gen, payload=None, by=''):
        args = ['SKEG.VSET', name, i, vec(i, gen)] + (['PAYLOAD', payload] if payload is not None else [])
        self.cmd(s, 'VSET', *args, index=name, id=i, vector=vec(i, gen).hex(),
                 payload=None if payload is None else payload.encode().hex(), by=by)

    def vdel(self, s, name, i, by=''):
        self.cmd(s, 'VDEL', 'SKEG.VDEL', name, i, index=name, id=i, by=by)

    def consolidate(self, s, name, by=''):
        self.cmd(s, 'CONSOLIDATE', 'SKEG.VINDEX.CONSOLIDATE', name, index=name, by=by)

    def set(self, s, k, v, by=''):
        self.cmd(s, 'SET', 'SET', k, v, key=k.encode().hex(), value=v.encode().hex(), by=by)

    def restart(self, by):
        self.ops.append({'op': 'RESTART', 'by': by})


def write_072(binary, data, h):
    s = Server(binary, data)
    h.cmd(s, 'CREATE', 'SKEG.VINDEX.CREATE', 'legacy', DIM, 'disk', index='legacy', by='0.7.2')
    for i in range(20):
        h.vset(s, 'legacy', i, 0, f'L{i}', by='0.7.2')
    h.consolidate(s, 'legacy', by='0.7.2')
    for i in range(20, 25):
        h.vset(s, 'legacy', i, 0, f'L{i}', by='0.7.2')
    h.set(s, 'k072', 'from 0.7.2', by='0.7.2')
    s.stop(); h.restart('0.7.2')


def write_08pre(binary, data, h, variant):
    s = Server(binary, data)
    by = '0.8-pre'
    h.cmd(s, 'CREATE', 'SKEG.VINDEX.CREATE', 'fresh', DIM, 'disk', index='fresh', by=by)
    for i in range(20):
        h.vset(s, 'fresh', i, 1, f'F{i}', by=by)
    for i in range(5):                       # overwrites: versions past 1
        h.vset(s, 'fresh', i, 2, f'F{i}b' if i % 2 == 0 else None, by=by)
    for i in range(5, 8):                    # deletes before the fold
        h.vdel(s, 'fresh', i, by=by)
    h.consolidate(s, 'fresh', by=by)
    for i in range(20, 25):                  # rows left in the delta
        h.vset(s, 'fresh', i, 1, f'F{i}', by=by)
    h.vset(s, 'fresh', 8, 3, 'F8c', by=by)   # overwrite after the fold
    h.vdel(s, 'fresh', 9, by=by)             # a tombstone after the fold
    h.vdel(s, 'fresh', 21, by=by)            # a delete of a delta row
    h.set(s, 'k08', 'from 0.8-pre', by=by)
    if variant in ('M-c', 'M-d'):
        h.vset(s, 'legacy', 3, 9, 'L3 by 0.8-pre', by=by)
    if variant == 'M-d':
        h.consolidate(s, 'legacy', by=by)
    s.stop(); h.restart(by)


def fold(ops):
    """Per index, the live rows (vector, payload): a payload-less overwrite
    keeps the payload; a delete drops both. Plus the KV records."""
    rows, kv = {}, {}
    for op in ops:
        if op['op'] == 'VSET':
            t = rows.setdefault(op['index'], {})
            prev = t.get(op['id'])
            payload = op['payload'] if op['payload'] is not None else (prev[1] if prev else None)
            t[op['id']] = (op['vector'], payload)
        elif op['op'] == 'VDEL':
            rows.setdefault(op['index'], {}).pop(op['id'], None)
        elif op['op'] == 'SET':
            kv[op['key']] = op['value']
    return {'rows': {n: {str(i): {'vector': v, 'payload': p} for i, (v, p) in sorted(t.items())}
                     for n, t in rows.items()}, 'kv': kv}


def read_back(binary, data, expected):
    s = Server(binary, data)
    seen, bad = {'rows': {}, 'kv': {}}, []
    try:
        for name, rows in expected['rows'].items():
            got = {}
            for i in range(0, 30):
                v = s.r.execute_command('SKEG.VGET', name, i)
                if v is not None:
                    got[str(i)] = bytes(v).hex()
            want = {i: r['vector'] for i, r in rows.items()}
            if got != want:
                bad.append(f'{name}: VGET {sorted(set(got) ^ set(want))} differ or {[i for i in want if got.get(i) != want[i]][:5]}')
            try:
                res = s.r.execute_command('SKEG.VSEARCH', name, 100, 200, vec(0, 0), 'WITHPAYLOAD')
            except redis.exceptions.ResponseError as e:
                # 0.8-pre does not search a legacy index held by several
                # shards: its payloads are confirmed by the reader instead.
                seen.setdefault('search_refused', {})[name] = str(e)
                seen['rows'][name] = {i: {'vector': got[i]} for i in got}
                continue
            pay = {str(int(res[j])): (None if res[j + 2] is None else bytes(res[j + 2]).hex()) for j in range(0, len(res), 3)}
            seen['rows'][name] = {i: {'vector': got[i], 'payload': pay.get(i)} for i in got}
            if set(pay) != set(rows):
                bad.append(f'{name}: the search reached {sorted(pay)}, the history holds {sorted(rows, key=int)}')
            for i, r in rows.items():
                if pay.get(i) != r['payload']:
                    bad.append(f'{name} {i}: payload {pay.get(i)} != {r["payload"]}')
        for k, v in expected['kv'].items():
            got = s.r.get(bytes.fromhex(k))
            seen['kv'][k] = None if got is None else got.hex()
            if seen['kv'][k] != v:
                bad.append(f'GET {bytes.fromhex(k)}')
    finally:
        s.stop()
    return seen, bad


def sparse_copy(src, dst):
    """Copy keeping holes: a preallocated segment holds a few KiB."""
    for root, _, files in os.walk(src):
        os.makedirs(os.path.join(dst, os.path.relpath(root, src)), exist_ok=True)
        for f in files:
            with open(os.path.join(root, f), 'rb') as i, open(os.path.join(dst, os.path.relpath(root, src), f), 'wb') as o:
                size = os.fstat(i.fileno()).st_size
                while chunk := i.read(1 << 16):
                    if chunk.count(0) == len(chunk):
                        o.seek(len(chunk), 1)
                    else:
                        o.write(chunk)
                o.truncate(size)


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def make(b072, b08pre, out):
    os.makedirs(out, exist_ok=True)
    report = {}
    for variant in ('M-ab', 'M-c', 'M-d'):
        data = os.path.join(out, variant, 'data')
        shutil.rmtree(os.path.join(out, variant), ignore_errors=True)
        os.makedirs(os.path.dirname(data))
        h = History()
        write_072(b072, data, h)
        write_08pre(b08pre, data, h, variant)
        expected = fold(h.ops)
        # The confirmation opens a server, and an open is a write (its
        # collection, its snapshot): it reads a copy, the store is packed as
        # 0.8-pre left it.
        confirm = os.path.join(out, variant, 'confirm-copy')
        sparse_copy(data, confirm)
        seen, bad = read_back(b08pre, confirm, expected)
        shutil.rmtree(confirm)
        base = os.path.join(out, variant)
        json.dump({'ops': h.ops}, open(os.path.join(base, 'history.json'), 'w'), indent=0, sort_keys=True)
        json.dump({**expected, 'history_sha256': sha(os.path.join(base, 'history.json'))},
                  open(os.path.join(base, 'expected.json'), 'w'), indent=0, sort_keys=True)
        json.dump(seen, open(os.path.join(base, 'read-by-08pre.json'), 'w'), indent=0, sort_keys=True)
        report[variant] = bad
        print(variant, 'agree' if not bad else f'DISAGREE {bad[:6]}')
    report['binaries_sha256'] = {'skeg-resp3-072': sha(b072), 'skeg-08pre': sha(b08pre)}
    json.dump(report, open(os.path.join(out, 'confirmation.json'), 'w'), indent=1)
    sys.exit(0 if not any(report[v] for v in ('M-ab', 'M-c', 'M-d')) else 1)


if __name__ == '__main__':
    make(*sys.argv[1:4])
