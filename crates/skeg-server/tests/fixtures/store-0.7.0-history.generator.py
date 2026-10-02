"""A 0.7.2 store with a known write history, its expected content, and
0.7.2's own confirmation of it.

  python history_fixture.py make <skeg-resp3 0.7.2> <dump072> <out>

Writes through the 0.7.2 server a recorded sequence of operations
(`history.json`), folds the history alone into `expected.json` (logical
content, and physical placement base/delta), then reads the stopped store
with `dump072` (0.7.2's own decoders, on a copy) and with the reopened
server. Any disagreement fails the generation: the expected content is never
taken from a reading.

Payloads and KV records share one key space per shard in 0.7.2: a payload
lives at `tenant(16) || "\\0vp" || name || id(8 LE)` on the shard of the id;
a KV key at its own bytes on the shard of the key. The fold models exactly
that.
"""
import base64, hashlib, json, os, shutil, signal, socket, struct, subprocess, sys, time

import redis

VINDEXES = [('docs', 4), ('doc', 8)]
MANDATORY = ['C1', 'C2', 'C3', 'C4', 'C5b', 'C5d', 'C6b', 'C6d', 'C7d', 'C7f', 'C8d', 'C8f', 'C9b', 'C9d', 'C10', 'C11']
OPTIONAL = ['C12', 'C13']
PER_SHARD = 2
WAL_HEADER = b'SKWL\x02'
# The release that writes the store: its log format, how it creates an
# index, and what it was built from. The confirmation is always 0.7.2's dump
# plus the writer's own server reopened.
WRITERS = {
    'v0.7.2': {'commit': '6262c7be349e6e6bb1237ebcd2bbfe4ba44d880d',
               'cargo_lock_sha256': '3535c6e7588ab13b851f5e7b8c126ee4ca7ebb005d47588549ef0bfce21936b2',
               'wal': 'V2', 'create_kind': None},
    'v0.7.0': {'commit': 'bdcf541dbe78e9ad2bf547e83d5db9102a9ecc25',
               'cargo_lock_sha256': 'cce2131de3d8c79ac1ccc6116a6c96d8b255f6c2e93fa6d13d6d0f5ba2ef424d',
               'wal': 'V1', 'create_kind': 'tq2'},
}
DUMP = {'skeg_072_commit': '6262c7be349e6e6bb1237ebcd2bbfe4ba44d880d',
        'cargo_lock_sha256': '3535c6e7588ab13b851f5e7b8c126ee4ca7ebb005d47588549ef0bfce21936b2',
        'build': 'cp dump072.rs crates/skeg-server/examples/ && '
                 'cargo build --release --locked --example dump072 -p skeg-server'}
BUILD = {'rustc': '1.96.0 (ac68faa20 2026-05-25)',
         'server_build': 'cargo build --release --locked --bin skeg-resp3',
         'archive': 'COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata --no-acls -czf <tgz> data'}
WRITER = 'v0.7.2'


def fixture_name(writer):
    return f'store-{writer[1:]}-history'


def h(b):
    return None if b is None else b.hex()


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
        # 0.7.2 has no SIGTERM handler: what it made durable is judged by
        # reading the store back.
        self.proc.send_signal(signal.SIGTERM)
        code = self.proc.wait(timeout=120)
        self.log.close()
        return code


def pk(name, i):
    return bytes(16) + b'\x00vp' + name.encode() + struct.pack('<Q', i)


def idkey(i):
    return struct.pack('<Q', i)


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def next_up(x):
    b = struct.unpack('<I', struct.pack('<f', x))[0]
    return struct.unpack('<f', struct.pack('<I', b + 1 if x >= 0 else b - 1))[0]


def vec(dim, i, gen):
    """Generation `gen` of row `i`: each generation one ulp above the last in
    one component, so a copy off by an ulp is a different row."""
    v = [1.0, f32(i * 1e-3), f32(0.25 + 0.01 * (i % 7)), 0.5, 0.125, f32(i % 11 * 0.1), 0.75, 2.0][:dim]
    for _ in range(gen):
        v[1] = next_up(v[1])
    return struct.pack(f'<{dim}f', *v)


def routes(dump, n, keys):
    out = subprocess.run([dump, 'route', str(n)] + [k.hex() for k in keys], check=True,
                         capture_output=True, text=True).stdout
    return {line.split('\t')[1]: int(line.split('\t')[2]) for line in out.splitlines()}


# ── the history ────────────────────────────────────────────────────────────

class Recorder:
    def __init__(self, server_bin, data):
        self.server_bin, self.data = server_bin, data
        self.s = Server(server_bin, data)
        self.ops = []

    def cmd(self, op, case, *args, **fields):
        try:
            reply = self.s.r.execute_command(*args)
            rec = {'op': op, 'case': case, **fields, 'ok': True, 'reply': repr(reply)}
        except redis.ResponseError as e:
            rec = {'op': op, 'case': case, **fields, 'ok': False, 'reply': str(e)}
            # Only an optional case may be refused, and then it is recorded
            # as unsupported; anything else ends the generation.
            if case not in OPTIONAL:
                raise SystemExit(f'0.7.2 refused {op} ({case}): {e}')
        self.ops.append(rec)
        return rec

    def vset(self, case, name, i, v, payload=None):
        args = ['SKEG.VSET', name, i, v] + ([] if payload is None else ['PAYLOAD', payload])
        return self.cmd('VSET', case, *args, vindex=name, id=i, vector=h(v), payload=h(payload))

    def vdel(self, case, name, i):
        return self.cmd('VDEL', case, 'SKEG.VDEL', name, i, vindex=name, id=i)

    def consolidate(self, name):
        return self.cmd('CONSOLIDATE', None, 'SKEG.VINDEX.CONSOLIDATE', name, vindex=name)

    def set(self, case, k, v):
        return self.cmd('SET', case, 'SET', k, v, key=h(k), value=h(v))

    def delete(self, case, k):
        return self.cmd('DEL', case, 'DEL', k, key=h(k))

    def restart(self):
        code = self.s.stop()
        self.ops.append({'op': 'RESTART', 'case': None, 'ok': True, 'reply': f'exit {code}'})
        self.s = Server(self.server_bin, self.data)


def pick_ids(dump, n):
    """PER_SHARD ids per shard for every case, from a fixed candidate range
    per case, so the choice is the same on every run with the same n."""
    cases = MANDATORY + OPTIONAL
    cand = {c: list(range(10_000 * (k + 1), 10_000 * (k + 1) + 400)) for k, c in enumerate(cases)}
    r = routes(dump, n, [idkey(i) for c in cases for i in cand[c]])
    ids = {}
    for c in cases:
        per = {s: [] for s in range(n)}
        for i in cand[c]:
            s = r[idkey(i).hex()]
            if len(per[s]) < PER_SHARD:
                per[s].append(i)
        assert all(len(v) == PER_SHARD for v in per.values()), f'{c}: not every shard covered'
        ids[c] = sorted(i for v in per.values() for i in v)
    return ids


def pick_collisions(dump, n):
    """D-a: ids whose payload key routes to the id's own shard (same) or to
    another (other)."""
    cand = list(range(900_000, 900_400))
    keys = [idkey(i) for i in cand] + [pk('docs', i) for i in cand]
    r = routes(dump, n, keys)
    same = [i for i in cand if r[idkey(i).hex()] == r[pk('docs', i).hex()]]
    other = [i for i in cand if r[idkey(i).hex()] != r[pk('docs', i).hex()]]
    return {'Da1': same[0], 'Da5': same[1], 'Da3': same[2], 'Da2': other[0], 'Da4': other[1]}


def write_history(rec, ids, coll):
    P = lambda name, c, i, tag: f'{name}:{c}:{i}:{tag}'.encode()
    for name, dim in VINDEXES:
        kind = WRITERS[WRITER]['create_kind']
        args = [name, dim] + ([kind] if kind else []) + ['disk']
        rec.cmd('VINDEX.CREATE', None, 'SKEG.VINDEX.CREATE', *args, vindex=name, dim=dim)
    # Before the fold.
    for name, dim in VINDEXES:
        for c in ('C1', 'C4', 'C5b'):
            for i in ids[c]:
                rec.vset(c, name, i, vec(dim, i, 0), P(name, 'A', i, 'P'))
        for i in ids['C3']:
            rec.vset('C3', name, i, vec(dim, i, 0), P(name, 'A', i, 'P'))
            rec.vset('C3', name, i, vec(dim, i, 1))
        for i in ids['C6b']:
            rec.vset('C6b', name, i, vec(dim, i, 0))
        for c in ('C7f', 'C8f'):
            for i in ids[c]:
                rec.vset(c, name, i, vec(dim, i, 0), P(name, 'A', i, 'P'))
                rec.vdel(c, name, i)
        for i in ids['C9b']:
            rec.vset('C9b', name, i, vec(dim, i, 0), b'')
    for name, _ in VINDEXES:
        rec.consolidate(name)
    # After the fold, in the delta.
    for name, dim in VINDEXES:
        for i in ids['C1']:
            rec.vset('C1', name, i, vec(dim, i, 1))
        for i in ids['C2']:
            rec.vset('C2', name, i, vec(dim, i, 0), P(name, 'A', i, 'P'))
            rec.vset('C2', name, i, vec(dim, i, 1))
        for i in ids['C4']:
            rec.vset('C4', name, i, vec(dim, i, 1))
            rec.vset('C4', name, i, vec(dim, i, 2))
        for i in ids['C5b']:
            rec.vset('C5b', name, i, vec(dim, i, 1), P(name, 'B', i, 'Q'))
        for i in ids['C5d']:
            rec.vset('C5d', name, i, vec(dim, i, 0), P(name, 'A', i, 'P'))
            rec.vset('C5d', name, i, vec(dim, i, 1), P(name, 'B', i, 'Q'))
        for i in ids['C6d']:
            rec.vset('C6d', name, i, vec(dim, i, 0))
        for i in ids['C7d']:
            rec.vset('C7d', name, i, vec(dim, i, 0), P(name, 'A', i, 'P'))
            rec.vdel('C7d', name, i)
            rec.vset('C7d', name, i, vec(dim, i, 1))
        for i in ids['C7f']:
            rec.vset('C7f', name, i, vec(dim, i, 1))
        for i in ids['C8d']:
            rec.vset('C8d', name, i, vec(dim, i, 0), P(name, 'A', i, 'P'))
            rec.vdel('C8d', name, i)
        for i in ids['C9d']:
            rec.vset('C9d', name, i, vec(dim, i, 0), b'')
        for i in ids['C10']:
            rec.vdel('C10', name, i)
        for i in ids['C11']:
            rec.vset('C11', name, i, vec(dim, i, 0), P(name, 'A', i, 'P'))
        # Optional: components 0.7.2 may refuse.
        for i in ids['C12']:
            v = list(struct.unpack(f'<{dim}f', vec(dim, i, 0))); v[-1] = -0.0
            rec.vset('C12', name, i, struct.pack(f'<{dim}f', *v), P(name, 'A', i, 'P'))
        for i in ids['C13']:
            v = list(struct.unpack(f'<{dim}f', vec(dim, i, 0))); v[-1] = struct.unpack('<f', struct.pack('<I', 1))[0]
            rec.vset('C13', name, i, struct.pack(f'<{dim}f', *v), P(name, 'A', i, 'P'))
    rec.restart()
    for name, dim in VINDEXES:
        for i in ids['C11']:
            rec.vset('C11', name, i, vec(dim, i, 1))
    # KV.
    rec.set('KV', b'k-set', b'v1')
    rec.set('KV', b'k-over', b'v1'); rec.set('KV', b'k-over', b'v2')
    rec.set('KV', b'k-del', b'v1'); rec.delete('KV', b'k-del')
    rec.set('KV', b'k-back', b'v1'); rec.delete('KV', b'k-back'); rec.set('KV', b'k-back', b'v3')
    rec.set('KV', b'\x00bin\nkey', b'\x00\xff')
    rec.set('KV', b'k-empty', b'')
    # D-a: KV keys shaped like a payload key of `docs`.
    d = 4
    rec.vset('Da1', 'docs', coll['Da1'], vec(d, coll['Da1'], 0))
    rec.set('Da1', pk('docs', coll['Da1']), b'kv-written-same-shard-live-no-payload')
    rec.vset('Da5', 'docs', coll['Da5'], vec(d, coll['Da5'], 0), b'docs:Da5:P')
    rec.set('Da5', pk('docs', coll['Da5']), b'kv-written-same-shard-live-payload')
    rec.vset('Da2', 'docs', coll['Da2'], vec(d, coll['Da2'], 0), b'docs:Da2:P')
    rec.set('Da2', pk('docs', coll['Da2']), b'kv-written-other-shard-live-payload')
    rec.vset('Da3', 'docs', coll['Da3'], vec(d, coll['Da3'], 0), b'docs:Da3:P')
    rec.vdel('Da3', 'docs', coll['Da3'])
    rec.set('Da3', pk('docs', coll['Da3']), b'kv-written-same-shard-deleted-id')
    rec.set('Da4', pk('docs', coll['Da4']), b'kv-written-other-shard-never-written-id')


# ── the fold: the history alone ────────────────────────────────────────────

def fold(history):
    """Expected content from the recorded operations only. Refused operations
    change nothing."""
    route = history['routes']
    n = history['n_shards']
    dims = {}
    base, delta = {}, {}      # name -> {id: vector hex}; delta: name -> [(id, vector|None)]
    kv = {s: {} for s in range(n)}
    for op in history['ops']:
        if not op['ok']:
            continue
        o = op['op']
        if o == 'VINDEX.CREATE':
            dims[op['vindex']] = op['dim']; base[op['vindex']] = {}; delta[op['vindex']] = []
        elif o in ('VSET', 'VDEL'):
            name, i = op['vindex'], op['id']
            live = merged_of(base[name], delta[name])
            if o == 'VSET':
                delta[name].append((i, op['vector']))
                if op['payload'] is not None:
                    k = pk(name, i).hex()
                    kv[route[idkey(i).hex()]][k] = op['payload']
            elif i in live:
                delta[name].append((i, None))
                kv[route[idkey(i).hex()]].pop(pk(name, i).hex(), None)
            else:
                delta[name].append((i, None))
        elif o == 'CONSOLIDATE':
            name = op['vindex']
            base[name] = merged_of(base[name], delta[name]); delta[name] = []
        elif o == 'SET':
            kv[route[op['key']]][op['key']] = op['value']
        elif o == 'DEL':
            kv[route[op['key']]].pop(op['key'], None)
    rows = {}
    for name in dims:
        merged = merged_of(base[name], delta[name])
        dview = merged_of({}, delta[name])
        touched = {op['id'] for op in history['ops'] if op.get('vindex') == name and 'id' in op}
        rows[name] = {}
        for i in sorted(touched):
            v = merged.get(i)
            payload = kv[route[idkey(i).hex()]].get(pk(name, i).hex()) if v is not None else None
            rows[name][str(i)] = {'logical': {'vector': v, 'payload': payload},
                                  'physical': {'base': base[name].get(i), 'delta': dview.get(i)}}
    records = []
    for s in range(n):
        for k, v in sorted(kv[s].items()):
            r = {'shard': s, 'key': k, 'value': v, 'served_by_get': route.get(k) == s}
            shaped = payload_shape(bytes.fromhex(k), dims)
            if shaped:
                name, i = shaped
                on_id_shard = route[idkey(i).hex()] == s
                live = str(i) in rows[name] and rows[name][str(i)]['logical']['vector'] is not None
                r['payload_shaped'] = {'vindex': name, 'id': i, 'on_id_shard': on_id_shard}
                r['served_as_payload'] = on_id_shard and live
                # Shape and place of a payload, no live row: a stale blob or a
                # user's KV record - the store cannot say which.
                r['ambiguous'] = on_id_shard and not live
            records.append(r)
    # The delta log of each shard, record by record, as the history predicts
    # it (0.7.2 `DiskVamanaIndex::insert`/`delete` append one framed record
    # each, live or not; CONSOLIDATE keeps only what came after it). A
    # prediction: accepted only where 0.7.2's own reading confirms it.
    wal = {}
    for name, dim in dims.items():
        wal[name] = {}
        for s in range(n):
            framed = WRITERS[history.get('writer', 'v0.7.2')]['wal'] == 'V2'
            out, off = [], len(WAL_HEADER) if framed else 0
            for i, v in delta[name]:
                if route[idkey(i).hex()] != s:
                    continue
                size = 1 + 8 + (4 * dim if v is not None else 0) + (4 if framed else 0)
                out.append({'seq': len(out), 'offset': off, 'len': size,
                            'kind': 'insert' if v is not None else 'delete', 'id': i, 'vector': v})
                off += size
            wal[name][str(s)] = out
    return {'n_shards': n, 'dims': dims, 'rows': rows, 'records': records, 'wal': wal}


def payload_shape(key, dims):
    """(vindex, id) when `key` has the exact shape of a tenant-zero payload
    key of an existing vindex, whoever wrote it."""
    head = bytes(16) + b'\x00vp'
    if not key.startswith(head) or len(key) < len(head) + 8:
        return None
    name = key[len(head):-8]
    try:
        name = name.decode()
    except UnicodeDecodeError:
        return None
    return (name, struct.unpack('<Q', key[-8:])[0]) if name in dims else None


def merged_of(base, log):
    m = dict(base)
    for i, v in log:
        if v is None:
            m.pop(i, None)
        else:
            m[i] = v
    return m


# ── 0.7.2's confirmation ───────────────────────────────────────────────────

def sparse_copy(src, dst):
    """Copy a store keeping its holes: a 512 MiB segment holds a few KiB of
    data, and a plain copy writes every zero."""
    block = 1 << 16
    for root, dirs, files in os.walk(src):
        rel = os.path.relpath(root, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for f in files:
            with open(os.path.join(root, f), 'rb') as i, open(os.path.join(dst, rel, f), 'wb') as o:
                size = os.fstat(i.fileno()).st_size
                while chunk := i.read(block):
                    if chunk.count(0) == len(chunk):
                        o.seek(len(chunk), 1)
                    else:
                        o.write(chunk)
                o.truncate(size)


def dump_store(dump, data, work, n, history):
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    copy = os.path.join(work, 'data')
    sparse_copy(data, copy)
    os.makedirs(os.path.join(work, 'views'))
    out = subprocess.run([dump, 'dump', copy, os.path.join(work, 'views'), str(n)]
                         + [f'{name}:{dim}' for name, dim in VINDEXES],
                         check=True, capture_output=True, text=True).stdout
    for s in range(n):
        for name, dim in VINDEXES:
            w = os.path.join(work, 'wal', f'{s}-{name}')
            shutil.copytree(os.path.join(copy, f'shard-{s}', f'vindex-{name}'), os.path.join(w, 'v'))
            got = subprocess.run([dump, 'wal', os.path.join(w, 'v'), str(dim), os.path.join(w, 'work')]
                                 + [str(i) for i in touched_ids(history, name)],
                                 check=True, capture_output=True, text=True).stdout
            out += ''.join(f'wal\t{s}\t{name}\t' + line[len('wal\t'):] + '\n' for line in got.splitlines())
    return (out,) + parse_dump(out)


def touched_ids(history, name):
    return sorted({op['id'] for op in history['ops'] if op.get('vindex') == name and 'id' in op})


def parse_dump(text):
    kv, vecs, wal = {}, {}, {}
    for line in text.splitlines():
        f = line.split('\t')
        if f[0] == 'kv':
            kv[(int(f[1]), f[2])] = f[3]
        elif f[0] == 'vec':
            key = (f[1], f[3], int(f[4]))
            assert key not in vecs, f'{key} twice'
            vecs[key] = (int(f[2]), f[5])
        elif f[0] == 'wal':
            wal.setdefault((f[2], f[1]), []).append(
                {'seq': int(f[3]), 'offset': int(f[4]), 'len': int(f[5]), 'kind': f[6], 'id': int(f[7]),
                 'vector': None if f[8] == '-' else f[8]})
    return kv, vecs, wal


def compare(expected, kv, vecs, wal, route):
    bad = []
    for name, shards in expected['wal'].items():
        for s, records in shards.items():
            got = wal.get((name, s), [])
            if got != records:
                bad.append(f'delta log {name} shard {s}: expected {len(records)} records, read {len(got)}; '
                           f'first difference {next((a, b) for a, b in zip(records + [None] * len(got), got + [None] * len(records)) if a != b)}')
    for (name, s) in wal:
        if s not in expected['wal'].get(name, {}):
            bad.append(f'delta log {name} shard {s}: not expected')
    want_kv = {(r['shard'], r['key']): r['value'] for r in expected['records']}
    for k in sorted(set(want_kv) | set(kv)):
        if want_kv.get(k) != kv.get(k):
            bad.append(f'record {k}: expected {want_kv.get(k)} read {kv.get(k)}')
    for view in ('merged', 'base', 'delta'):
        want = {}
        for name, rows in expected['rows'].items():
            for i, row in rows.items():
                v = row['logical']['vector'] if view == 'merged' else row['physical'][view]
                if v is not None:
                    want[(view, name, int(i))] = (route[idkey(int(i)).hex()], v)
        got = {k: v for k, v in vecs.items() if k[0] == view}
        for k in sorted(set(want) | set(got)):
            if want.get(k) != got.get(k):
                bad.append(f'vector {k}: expected {want.get(k)} read {got.get(k)}')
    return bad


def read_by_server(server_bin, data, expected, route):
    """The reopened 0.7.2 server: GET of every record key, and a search with
    payloads as an additional check (not exhaustive)."""
    s = Server(server_bin, data)
    r = s.r
    gets = {}
    for rec in expected['records']:
        if rec['served_by_get']:
            v = r.get(bytes.fromhex(rec['key']))
            gets[rec['key']] = h(v)
    searched = {}
    for name, dim in VINDEXES:
        res = r.execute_command('SKEG.VSEARCH', name, 5000, 5000, vec(dim, 0, 0), 'WITHPAYLOAD')
        searched[name] = {str(int(res[j])): h(res[j + 2]) for j in range(0, len(res), 3)}
    code = s.stop()
    return {'get': gets, 'search': searched, 'exit': code}


def check_server(expected, seen):
    bad = []
    for rec in expected['records']:
        if rec['served_by_get'] and seen['get'].get(rec['key']) != rec['value']:
            bad.append(f"GET {rec['key']}: expected {rec['value']} read {seen['get'].get(rec['key'])}")
    for name, hits in seen['search'].items():
        rows = expected['rows'][name]
        for i, p in hits.items():
            row = rows.get(i)
            if row is None or row['logical']['vector'] is None:
                bad.append(f'search {name}: {i} is not a live row')
            elif row['logical']['payload'] != p:
                bad.append(f"search {name} {i}: payload expected {row['logical']['payload']} read {p}")
    return bad


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def make(server_bin, dump, out):
    os.makedirs(out, exist_ok=True)
    data = os.path.join(out, 'data')
    assert not os.path.exists(data), 'refusing to write over an existing store'
    free = shutil.disk_usage(out).free
    if free < 4 << 30:
        raise SystemExit(f'{free >> 20} MiB free: the run wants 4 GiB of headroom')
    rec = Recorder(server_bin, data)
    n = sum(1 for e in os.listdir(data) if e.startswith('shard-'))
    ids = pick_ids(dump, n)
    coll = pick_collisions(dump, n)
    write_history(rec, ids, coll)
    rec.s.stop()
    # Routes of every key the history names, from 0.7.2's own function.
    keys = set()
    for op in rec.ops:
        if 'id' in op:
            keys.add(idkey(op['id'])); keys.add(pk(op['vindex'], op['id']))
        if 'key' in op:
            keys.add(bytes.fromhex(op['key']))
            shaped = payload_shape(bytes.fromhex(op['key']), dict(VINDEXES))
            if shaped:
                keys.add(idkey(shaped[1]))
    route = routes(dump, n, sorted(keys))
    history = {'n_shards': n, 'ids': ids, 'collisions': coll, 'routes': route, 'ops': rec.ops}
    if WRITER != 'v0.7.2':
        history['writer'] = WRITER
    hp = os.path.join(out, 'history.json')
    json.dump(history, open(hp, 'w'), indent=0, sort_keys=True)

    refused = sorted({op['case'] for op in rec.ops if not op['ok'] and op['case']})
    missing = [c for c in MANDATORY if c in refused]
    expected = fold(json.load(open(hp)))
    expected['history_sha256'] = sha(hp)
    expected['unsupported'] = [c for c in OPTIONAL if c in refused]
    ep = os.path.join(out, 'expected.json')
    json.dump(expected, open(ep, 'w'), indent=0, sort_keys=True)

    prove_sparse_copy(data, os.path.join(out, 'sparse-proof'))
    text, kv, vecs, wal = dump_store(dump, data, os.path.join(out, 'dump-work'), n, history)
    open(os.path.join(out, 'dump072.tsv'), 'w').write(text)
    bad = compare(expected, kv, vecs, wal, route)
    reread = os.path.join(out, 'server-copy')
    shutil.rmtree(reread, ignore_errors=True)
    sparse_copy(data, reread)
    seen = read_by_server(server_bin, reread, expected, route)
    json.dump(seen, open(os.path.join(out, 'read_by_072.json'), 'w'), indent=0, sort_keys=True)
    bad += check_server(expected, seen)
    if missing:
        bad.append(f'mandatory cases refused by 0.7.2: {missing}')
    report = {'agree': not bad, 'disagreements': bad, 'refused_cases': refused,
              'unsupported_optional': expected['unsupported'],
              'sha256': {'history.json': sha(hp), 'expected.json': sha(ep),
                         'dump072.tsv': sha(os.path.join(out, 'dump072.tsv')),
                         'read_by_072.json': sha(os.path.join(out, 'read_by_072.json')),
                         'server': sha(server_bin), 'dump072': sha(dump),
                         'generator': sha(__file__)}}
    json.dump(report, open(os.path.join(out, 'report.json'), 'w'), indent=1, sort_keys=True)
    if not bad:
        package(out, server_bin, dump, report)
    print('agree' if not bad else f'DISAGREE ({len(bad)})', 'refused:', refused)
    for b in bad[:20]:
        print(' ', b)
    sys.exit(0 if not bad else 1)


def prove_sparse_copy(data, at):
    """Before copying a whole store: one segment copied must stay sparse,
    or eight of them fill the disk."""
    seg = next(os.path.join(r, f) for r, _, fs in os.walk(data) for f in fs if f.endswith('.seg'))
    shutil.rmtree(at, ignore_errors=True)
    os.makedirs(at)
    sparse_copy(os.path.dirname(seg), at)
    copied = os.stat(os.path.join(at, os.path.basename(seg)))
    if copied.st_blocks * 512 > 2 * os.stat(seg).st_blocks * 512 + (1 << 20):
        raise SystemExit(f'the copy of {seg} is not sparse: {copied.st_blocks * 512} bytes on disk')
    shutil.rmtree(at)


def package(out, server_bin, dump, report):
    """The fixture as it goes into the repository, tied by sha256."""
    fx = os.path.abspath(os.path.join(out, 'fixture'))
    os.makedirs(fx, exist_ok=True)
    base = os.path.join(fx, fixture_name(WRITER))
    # The writer's own server, reopened.
    read_by = '.read-by-' + WRITER[1:].replace('.', '') + '.json'
    env = dict(os.environ, COPYFILE_DISABLE='1')
    subprocess.run(['tar', '--no-xattrs', '--no-mac-metadata', '--no-acls', '-czf', base + '.tgz', 'data'],
                   cwd=out, env=env, check=True)
    here = os.path.dirname(os.path.abspath(__file__))
    for src, suffix in [(os.path.join(out, 'history.json'), '.history.json'),
                        (os.path.join(out, 'expected.json'), '.expected.json'),
                        (os.path.join(out, 'dump072.tsv'), '.confirm-072.tsv'),
                        (os.path.join(out, 'read_by_072.json'), read_by),
                        (os.path.abspath(__file__), '.generator.py'),
                        (os.path.join(here, 'dump072.rs'), '.dump072.rs')]:
        shutil.copyfile(src, base + suffix)
    names = {'store': '.tgz', 'history': '.history.json', 'expected': '.expected.json',
             'confirm_dump': '.confirm-072.tsv', 'confirm_server': read_by,
             'generator': '.generator.py', 'dump_source': '.dump072.rs'}
    manifest = {'sha256': {k: sha(base + v) for k, v in names.items()},
                'binaries_sha256': {'server': sha(server_bin), 'dump': sha(dump)},
                'confirmation_agreed': report['agree'], 'disagreements': report['disagreements'],
                'unsupported_optional': report['unsupported_optional'],
                'made_with': {'writer': {'tag': WRITER, **{k: v for k, v in WRITERS[WRITER].items()
                                                           if k in ('commit', 'cargo_lock_sha256')}},
                              'dump': DUMP, **BUILD}}
    json.dump(manifest, open(base + '.manifest.json', 'w'), indent=1, sort_keys=True)


def check(run):
    """Refold a run's history and compare with the 0.7.2 readings it
    recorded; used to show the comparison bites (oracle mutants)."""
    history = json.load(open(os.path.join(run, 'history.json')))
    expected = fold(history)
    kv, vecs, wal = parse_dump(open(os.path.join(run, 'dump072.tsv')).read())
    bad = compare(expected, kv, vecs, wal, history['routes'])
    bad += check_server(expected, json.load(open(os.path.join(run, 'read_by_072.json'))))
    print('agree' if not bad else f'DISAGREE ({len(bad)})')
    for x in bad[:5]:
        print(' ', x)
    sys.exit(0 if not bad else 1)


if __name__ == '__main__':
    if sys.argv[1] == 'make':
        if len(sys.argv) > 5:
            assert sys.argv[5] == '--writer' and sys.argv[6] in WRITERS, sys.argv[5:]
            WRITER = sys.argv[6]
        make(*sys.argv[2:5])
    elif sys.argv[1] == 'check':
        check(sys.argv[2])
    elif sys.argv[1] == 'fold':
        json.dump(fold(json.load(open(sys.argv[2]))), sys.stdout, indent=0, sort_keys=True)
