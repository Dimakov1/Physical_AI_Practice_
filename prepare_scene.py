"""Загрузка только файлов Panda из закреплённой версии MuJoCo Menagerie."""
import hashlib
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REVISION = '1b86ece576591213e2b666ebf59508454200ca97'
ROOT = Path(importlib.util.find_spec("mujoco_playground").origin).parent
TARGET = ROOT / 'external_deps/mujoco_menagerie'
FOLDER = 'franka_emika_panda'


def install(entry):
    path = TARGET / entry['path']
    if path.exists() and path.stat().st_size == entry['size']:
        return
    with urlopen(entry['download_url'], timeout=90) as response:
        data = response.read()
    prefix = f'blob {len(data)}\0'.encode()
    if hashlib.sha1(prefix + data).hexdigest() != entry['sha']:
        raise ValueError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)


if __name__ == '__main__':
    items = []
    for subdir in [FOLDER, FOLDER+'/assets']:
        url = f'https://api.github.com/repos/google-deepmind/mujoco_menagerie/contents/{subdir}?ref={REVISION}'
        with urlopen(url, timeout=60) as response:
            items.extend(x for x in json.load(response) if x['type']=='file' and
                         (subdir.endswith('assets') or x['name'].endswith('.xml')))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(install,items))
    print('Готово:', len(items), 'файлов сцены')
