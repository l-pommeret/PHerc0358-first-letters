"""fetch_weights.py DEST : downloads the public Reader V3 weights (if DEST does not exist) and checks their SHA-256."""
import sys, os, hashlib, urllib.request
sys.dont_write_bytecode = True
URL = os.environ.get('READER_V3_URL', 'https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth')
SHA256 = 'ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a'   # 138,379,659 bytes
dest = sys.argv[1]
if not os.path.exists(dest):
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True); tmp = dest + '.part'
    print('downloading', URL, flush=True)
    with urllib.request.urlopen(URL, timeout=300) as r, open(tmp, 'wb') as f:
        while True:
            b = r.read(1 << 22)
            if not b: break
            f.write(b)
    os.replace(tmp, dest)
h = hashlib.sha256()
with open(dest, 'rb') as f:
    for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
if h.hexdigest() != SHA256: sys.exit('Reader V3 weights %s: sha256 %s, expected %s' % (dest, h.hexdigest(), SHA256))
print('Reader V3 weights OK', dest, 'sha256', SHA256, flush=True)
