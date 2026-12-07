"""Stage original course inputs locally and rebuild the original notebook input ZIPs."""
import argparse, hashlib, json, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument('source', type=Path, help='Original project2_data.zip or directory containing CSV files')
p.add_argument('--packages', action='store_true', help='Build input ZIPs for original Colab notebooks')
a = p.parse_args()
manifest = json.loads((ROOT/'data_manifest.json').read_text())
if a.source.is_dir():
    data = {name: (a.source/name).read_bytes() for name in manifest}
else:
    with zipfile.ZipFile(a.source) as z:
        data = {}
        for name in manifest:
            matches = [n for n in z.namelist() if Path(n).name == name and not n.startswith('__MACOSX/')]
            if len(matches) != 1: raise ValueError(f'Expected one {name}: {matches}')
            data[name] = z.read(matches[0])
for name, content in data.items():
    assert hashlib.sha256(content).hexdigest() == manifest[name], f'Unexpected data: {name}'
for version, filename in [('v1','project2_code.zip'),('v2','project2_v2_code.zip'),('v3','project2_v3_code.zip')]:
    folder = ROOT/version
    for name, content in data.items(): (folder/name).write_bytes(content)
    if a.packages:
        dest = ROOT/'reproduction_packages'/filename
        dest.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(folder.iterdir()):
                if f.is_file() and not f.name.startswith(('submission','selected','v3_metrics','v2_metrics','results')):
                    z.write(f,f.name)
                elif f.is_dir() and f.name == 'v2_adapter':
                    for q in f.rglob('*'):
                        if q.is_file(): z.write(q,q.relative_to(folder))
        print('Created',dest)
print('Original course CSV hashes verified; inputs staged for V1–V3.')
