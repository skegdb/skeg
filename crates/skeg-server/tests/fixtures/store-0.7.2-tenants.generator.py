"""A 0.7.2 multi-tenant store with a known history, its expected content per
tenant, and 0.7.2's own confirmation of it.

  python tenant_fixture.py make <skeg-server 0.7.2 (tenant)> <mkauth072> <dump072> <out>

Three clients of one 0.7.2 multi-tenant server: the anonymous tenant, alice
and bob. Each writes the SAME index name, the SAME ids and the SAME KV keys,
with contents of its own: rows with payloads, folded; overwrites without a
payload (the payload stays); deletes; rows left in the delta; a restart. The
expected content is the history folded per tenant; the confirmation is the
reopened 0.7.2 server read by each client, and 0.7.2's dump of the files.
Any disagreement fails the generation.
"""
import hashlib, json, os, shutil, signal, socket, struct, subprocess, sys, time

import redis

DIM = 4
USERS = {'alice': ('alice', 'alice-pw'), 'bob': ('bob', 'bob-pw')}
FIXTURE = 'store-0.7.2-tenants'


def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p


class Server:
    def __init__(self, binary, data, auth):
        self.port = free_port()
        env = {k: v for k, v in os.environ.items() if not k.startswith('SKEG_')}
        self.log = open(str(data) + '.log', 'a')
        self.proc = subprocess.Popen([binary, '--data-dir', str(data), '--addr', f'127.0.0.1:{self.port}',
                                      '--tenant-auth', str(auth)], env=env, stdout=self.log, stderr=subprocess.STDOUT)
        t = time.time()
        while True:
            try:
                socket.create_connection(('127.0.0.1', self.port), timeout=1).close(); break
            except OSError:
                if self.proc.poll() is not None or time.time() - t > 120:
                    raise SystemExit(f'server did not start, see {data}.log')
                time.sleep(0.2)

    def client(self, user):
        if user is None:
            return redis.Redis(host='127.0.0.1', port=self.port, protocol=3)
        u, p = USERS[user]
        return redis.Redis(host='127.0.0.1', port=self.port, protocol=3, username=u, password=p)

    def stop(self):
        self.proc.send_signal(signal.SIGTERM)
        code = self.proc.wait(timeout=120)
        self.log.close()
        return code


def vec(tenant_no, i, gen):
    return struct.pack('<4f', 1.0, i * 1e-3, 0.25 * tenant_no + 0.01 * gen, 0.5)


def write(r, t, label, ops):
    """One tenant's history, recorded."""
    def cmd(op, *args, **f):
        reply = r.execute_command(*args)
        ops.append({'tenant': label, 'op': op, **f, 'reply': repr(reply)})
    cmd('CREATE', 'SKEG.VINDEX.CREATE', 'docs', DIM, 'disk')
    for i in range(40):
        cmd('VSET', 'SKEG.VSET', 'docs', i, vec(t, i, 0), 'PAYLOAD', f'{label} n={i}', id=i,
            vector=vec(t, i, 0).hex(), payload=f'{label} n={i}'.encode().hex())
    cmd('CONSOLIDATE', 'SKEG.VINDEX.CONSOLIDATE', 'docs')
    for i in range(10):
        cmd('VSET', 'SKEG.VSET', 'docs', i, vec(t, i, 1), id=i, vector=vec(t, i, 1).hex(), payload=None)
    for i in range(10, 15):
        cmd('VDEL', 'SKEG.VDEL', 'docs', i, id=i)
    for i in range(40, 50):
        cmd('VSET', 'SKEG.VSET', 'docs', i, vec(t, i, 2), 'PAYLOAD', f'{label} late={i}', id=i,
            vector=vec(t, i, 2).hex(), payload=f'{label} late={i}'.encode().hex())
    for k, v in [('shared', f'{label} shared'), ('mine', f'{label} only'), ('gone', 'x')]:
        cmd('SET', 'SET', k, v, key=k.encode().hex(), value=v.encode().hex())
    cmd('DEL', 'DEL', 'gone', key=b'gone'.hex())


def fold(ops):
    """Per tenant: live rows (vector, payload) and KV, from the history only.
    A payload-less overwrite keeps the payload; a delete drops both."""
    out = {}
    for op in ops:
        t = out.setdefault(op['tenant'], {'rows': {}, 'kv': {}})
        if op['op'] == 'VSET':
            prev = t['rows'].get(op['id'])
            payload = op['payload'] if op['payload'] is not None else (prev[1] if prev else None)
            t['rows'][op['id']] = (op['vector'], payload)
        elif op['op'] == 'VDEL':
            t['rows'].pop(op['id'], None)
        elif op['op'] == 'SET':
            t['kv'][op['key']] = op['value']
        elif op['op'] == 'DEL':
            t['kv'].pop(op['key'], None)
    return {label: {'rows': {str(i): {'vector': v, 'payload': p} for i, (v, p) in sorted(t['rows'].items())},
                    'kv': t['kv']} for label, t in out.items()}


def read_back(r, label):
    res = r.execute_command('SKEG.VSEARCH', 'docs', 100, 200, vec(0, 0, 0), 'WITHPAYLOAD')
    rows = {str(int(res[j])): (None if res[j + 2] is None else bytes(res[j + 2]).hex()) for j in range(0, len(res), 3)}
    kv = {k: (lambda v: None if v is None else v.hex())(r.get(k)) for k in ['shared', 'mine', 'gone']}
    return {'search_payloads': dict(sorted(rows.items(), key=lambda x: int(x[0]))), 'get': kv}


def sparse_copy(src, dst):
    """Copy keeping holes: a 512 MiB segment holds a few KiB."""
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


def make(server, mkauth, dump, out):
    os.makedirs(out, exist_ok=True)
    data, auth = os.path.join(out, 'data'), os.path.join(out, 'auth.kdb')
    assert not os.path.exists(data)
    ids = subprocess.run([mkauth, auth] + [f'{u}:{t}:{p}' for u, (t, p) in USERS.items()],
                         check=True, capture_output=True, text=True).stdout
    tenants = {l.split('\t')[1]: l.split('\t')[2].strip() for l in ids.splitlines()}
    s = Server(server, data, auth)
    ops = []
    for no, label in enumerate(['anon', 'alice', 'bob']):
        write(s.client(None if label == 'anon' else label), no, label, ops)
    s.stop()
    s = Server(server, data, auth)
    seen = {label: read_back(s.client(None if label == 'anon' else label), label) for label in ['anon', 'alice', 'bob']}
    s.stop()
    history = {'tenants': {'anon': '0' * 32, **tenants}, 'ops': ops}
    expected = fold(ops)
    bad = []
    for label, e in expected.items():
        want = {i: r['payload'] for i, r in e['rows'].items()}
        got = seen[label]['search_payloads']
        if got != want:
            bad.append(f'{label}: search payloads {got} != {want}')
        for k in ['shared', 'mine', 'gone']:
            if seen[label]['get'][k] != e['kv'].get(k.encode().hex()):
                bad.append(f'{label}: GET {k}')
    hp, ep = os.path.join(out, 'history.json'), os.path.join(out, 'expected.json')
    json.dump(history, open(hp, 'w'), indent=0, sort_keys=True)
    json.dump({**expected, 'history_sha256': sha(hp)}, open(ep, 'w'), indent=0, sort_keys=True)
    json.dump(seen, open(os.path.join(out, 'read_by_072.json'), 'w'), indent=0, sort_keys=True)
    # 0.7.2's dump of the files, on a copy: every row of every tenant's index.
    work = os.path.join(out, 'dump-work')
    shutil.rmtree(work, ignore_errors=True)
    sparse_copy(data, os.path.join(work, 'data'))
    os.makedirs(os.path.join(work, 'views'))
    n = len([e for e in os.listdir(data) if e.startswith('shard-')])
    names = ['docs'] + [f'{t}::docs' for t in tenants.values()]
    text = subprocess.run([dump, 'dump', os.path.join(work, 'data'), os.path.join(work, 'views'), str(n)]
                          + [f'{nm}:{DIM}' for nm in names], check=True, capture_output=True, text=True).stdout
    open(os.path.join(out, 'dump072.tsv'), 'w').write(text)
    merged = {}
    for line in text.splitlines():
        f = line.split('\t')
        if f[0] == 'vec' and f[1] == 'merged':
            merged[(f[3], f[4])] = f[5]
    label_of = {'docs': 'anon', **{f'{t}::docs': u for u, t in tenants.items()}}
    for (nm, i), v in merged.items():
        if expected[label_of[nm]]['rows'].get(i, {}).get('vector') != v:
            bad.append(f'dump {nm} {i}')
    for label, e in expected.items():
        nm = 'docs' if label == 'anon' else f'{tenants[label]}::docs'
        if sorted(i for (x, i) in merged if x == nm) != sorted(e['rows']):
            bad.append(f'dump {nm}: rows differ from the history')
    report = {'agree': not bad, 'disagreements': bad}
    print('agree' if not bad else f'DISAGREE {bad[:5]}')
    if bad:
        sys.exit(1)
    fx = os.path.abspath(os.path.join(out, 'fixture')); os.makedirs(fx)
    base = os.path.join(fx, FIXTURE)
    subprocess.run(['tar', '--no-xattrs', '--no-mac-metadata', '--no-acls', '-czf', base + '.tgz', 'data', 'auth.kdb'],
                   cwd=out, env=dict(os.environ, COPYFILE_DISABLE='1'), check=True)
    here = os.path.dirname(os.path.abspath(__file__))
    for src, suf in [(hp, '.history.json'), (ep, '.expected.json'), (os.path.join(out, 'dump072.tsv'), '.confirm-072.tsv'),
                     (os.path.join(out, 'read_by_072.json'), '.read-by-072.json'), (os.path.abspath(__file__), '.generator.py'),
                     (os.path.join(here, 'mkauth072.rs'), '.mkauth072.rs'),
                     (os.path.join(here, '..', 'na3t2-history-2026-10-01', 'dump072.rs'), '.dump072.rs')]:
        shutil.copyfile(src, base + suf)
    names_ = {'store': '.tgz', 'history': '.history.json', 'expected': '.expected.json', 'confirm_dump': '.confirm-072.tsv',
              'confirm_server': '.read-by-072.json', 'generator': '.generator.py', 'mkauth_source': '.mkauth072.rs', 'dump_source': '.dump072.rs'}
    json.dump({'sha256': {k: sha(base + v) for k, v in names_.items()},
               'binaries_sha256': {'server': sha(server), 'mkauth': sha(mkauth), 'dump': sha(dump)},
               'made_with': {'skeg_072_commit': '6262c7be349e6e6bb1237ebcd2bbfe4ba44d880d',
                             'server_build': 'cargo build --release --locked -p skeg-server-tenant',
                             'mkauth_build': 'cp mkauth072.rs crates/skeg-tenant/examples/ && cargo build --release --locked -p skeg-tenant --example mkauth072'},
               'confirmation_agreed': True}, open(base + '.manifest.json', 'w'), indent=1, sort_keys=True)


if __name__ == '__main__':
    make(*sys.argv[2:6])
