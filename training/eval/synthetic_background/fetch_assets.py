"""Fetch Poly Haven CC0 models/textures and the CesiumMan character, recording sources.

python fetch_assets.py --out ASSETS
Writes ASSETS/catalog.json (dimensions in metres, files, checksums) used by generate.py.
"""
import argparse
import hashlib
import json
from pathlib import Path
import requests
from catalog import MODELS, TEXTURES

API = 'https://api.polyhaven.com'
HEADERS = {'User-Agent': 'OCCAM-background-diagnostic/1.0'}


def download(url, path, md5=None):
    if not path.exists():
        r = requests.get(url, headers=HEADERS, timeout=300)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    if md5 and hashlib.md5(path.read_bytes()).hexdigest() != md5:
        path.unlink()
        raise ValueError(f'MD5 mismatch: {url}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def info(asset):
    r = requests.get(f'{API}/info/{asset}', headers=HEADERS, timeout=60)
    r.raise_for_status()
    meta = r.json()
    return dict(name=meta['name'], authors=sorted(meta['authors']),
                dimensions_m=[d/1000 for d in meta['dimensions']])


def fetch_model(asset, root):
    files = requests.get(f'{API}/files/{asset}', headers=HEADERS, timeout=60).json()
    entry = files['gltf']['1k']['gltf']
    folder = root/'models'/asset
    main = folder/Path(entry['url']).name
    hashes = {main.name: download(entry['url'], main, entry.get('md5'))}
    for rel, inc in entry['include'].items():
        hashes[rel] = download(inc['url'], folder/rel, inc.get('md5'))
    return dict(info(asset), kind='model', file=str(main.relative_to(root)), sha256=hashes,
                page=f'https://polyhaven.com/a/{asset}', license='CC0')


def fetch_texture(asset, root):
    files = requests.get(f'{API}/files/{asset}', headers=HEADERS, timeout=60).json()
    entry = files['Diffuse']['1k']['jpg']
    path = root/'textures'/f'{asset}_diff_1k.jpg'
    return dict(info(asset), kind='texture', file=str(path.relative_to(root)),
                sha256={path.name: download(entry['url'], path, entry.get('md5'))},
                page=f'https://polyhaven.com/a/{asset}', license='CC0')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    catalog = {}
    for asset in MODELS:
        catalog[asset] = fetch_model(asset, a.out)
        print('model', asset, flush=True)
    for asset in TEXTURES:
        catalog[asset] = fetch_texture(asset, a.out)
        print('texture', asset, flush=True)
    # Textured and skinned character supplied by Cesium through Khronos sample assets.
    base = 'https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/CesiumMan/'
    character = a.out/'CesiumMan.glb'
    sha = download(base+'glTF-Binary/CesiumMan.glb', character)
    for document in ('LICENSE.md', 'README.md'):
        r = requests.get(base+document, timeout=60)
        r.raise_for_status()
        (a.out/('CesiumMan-'+document)).write_text(r.text)
    catalog['CesiumMan'] = dict(name='Cesium Man', authors=['Cesium'], kind='character',
                                file=character.name, sha256={character.name: sha},
                                page='https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CesiumMan',
                                license='CC-BY-4.0')
    (a.out/'catalog.json').write_text(json.dumps(dict(
        credit='Models and textures: Poly Haven (CC0). Character: Cesium (CC-BY-4.0).',
        assets=catalog), indent=2))
    print(a.out/'catalog.json')


if __name__ == '__main__':
    main()
