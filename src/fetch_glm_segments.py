"""Download GLM layer-segment files from a public Kaggle dataset, to keep our own copy of them.

The GLM likelihood stage (src/latest_predict_seven_center_glm2.py) needs 25 GGUF segment files (19 of GLM-5.3, 6 of
GLM-5.3-Flash), looked up by file name and exact size. The mirrors we used were emptied by their owner on
2026-11-30; this script copies the files from another public dataset to a local folder, from which
`kaggle datasets create` uploads them under our account.

For every file of DATASET that is in the launcher's SEGMENTS list: download it (one `kaggle datasets download -f`
per file, --jobs at a time), check its size against the list, retry up to 3 times. A file already there with the
right size is skipped, so the script can be rerun after an interruption. At the end the sha256 of every file is
written to logs/segments_sha256_<dataset name>.txt (name, bytes, sha256): our record of what was copied.
Nothing is executed or loaded: the files are only stored and hashed.

    python src/fetch_glm_segments.py jinghengwu/ntl-flash-iq3xxs-segs upload/ntl-glm53-flash-iq3xxs-segs --jobs 3
"""
import argparse, ast, csv, hashlib, io, os, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor

KAGGLE = os.path.join(os.path.dirname(sys.executable), 'kaggle')


def segments():
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'latest_predict_seven_center_glm2.py')).read()
    return next(ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'SEGMENTS')


def log(msg): print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def fetch(dataset, name, size, out):
    path = os.path.join(out, name)
    for attempt in (1, 2, 3):
        if os.path.isfile(path) and os.path.getsize(path) == size: return name, 'ok'
        for stale in (path, path + '.zip'):
            if os.path.exists(stale): os.remove(stale)
        t = time.time()
        r = subprocess.run([KAGGLE, 'datasets', 'download', dataset, '-f', name, '-p', out, '-q'], capture_output=True, text=True)
        if os.path.isfile(path + '.zip') and not os.path.isfile(path):  # some files are served zipped
            with zipfile.ZipFile(path + '.zip') as z: z.extract(name, out)
            os.remove(path + '.zip')
        got = os.path.getsize(path) if os.path.isfile(path) else -1
        log(f'{name}: attempt {attempt}, {got:,d} of {size:,d} bytes in {time.time() - t:.0f} s ({max(got, 0) / 1e6 / max(time.time() - t, 1):.0f} MB/s)'
            + ('' if got == size else f'  exit {r.returncode} {(r.stderr or r.stdout).strip()[-200:]}'))
    return name, 'ok' if os.path.isfile(path) and os.path.getsize(path) == size else 'FAILED'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset'); ap.add_argument('out'); ap.add_argument('--jobs', type=int, default=3)
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.makedirs(a.out, exist_ok=True)
    seg = segments()
    listing = subprocess.run([KAGGLE, 'datasets', 'files', a.dataset, '-v', '--page-size', '200'], capture_output=True, text=True, check=True).stdout
    rows = [(r['name'], int(r['size'])) for r in csv.DictReader(io.StringIO(listing)) if r.get('name') and (r.get('size') or '').isdigit()]
    want = [(n, s) for n, s in rows if n in seg]
    bad = [(n, s) for n, s in want if seg[n] != s]
    assert want and not bad, f'{a.dataset}: no segment of our list, or sizes differ: {bad}'
    total = sum(s for _, s in want); free = os.statvfs(a.out).f_bavail * os.statvfs(a.out).f_frsize
    log(f'{a.dataset}: {len(want)} segment files, {total / 1e9:.1f} GB, all with the sizes of our list; free disk {free / 1e9:.1f} GB; {a.jobs} downloads at a time')
    assert free > total + 20e9, 'not enough free disk'
    T = time.time()
    with ThreadPoolExecutor(a.jobs) as ex: res = list(ex.map(lambda q: fetch(a.dataset, q[0], q[1], a.out), want))
    failed = [n for n, st in res if st != 'ok']
    log(f'downloads finished in {(time.time() - T) / 60:.0f} min; failed: {failed or "none"}')
    if failed: raise SystemExit(1)
    rec = f'logs/segments_sha256_{a.dataset.split("/")[-1]}.txt'
    with open(rec, 'w') as f:
        f.write(f'# {a.dataset}, downloaded {time.strftime("%Y-%m-%d %H:%M")}: name, bytes, sha256\n')
        for n, s in sorted(want):
            line = f'{n}  {s}  {sha256(os.path.join(a.out, n))}'; f.write(line + '\n'); log(line)
    log(f'all {len(want)} files present with the right sizes; sha256 list in {rec}; total {(time.time() - T) / 60:.0f} min')


if __name__ == '__main__':
    main()
