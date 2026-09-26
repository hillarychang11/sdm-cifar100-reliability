"""Download the official CIFAR-100-C archive and extract requested arrays only."""
import hashlib
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlretrieve
from data import CORRUPTIONS

URL = 'https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1'
MD5 = '11f0ed0f1191edbf9fa23466ae6021d3'


def download_corruptions(root='data', corruptions=CORRUPTIONS):
    root = Path(root)
    destination = root / 'CIFAR-100-C'
    destination.mkdir(parents=True, exist_ok=True)
    names = ['labels.npy'] + [f'{name}.npy' for name in corruptions]
    if any(Path(name).name != name for name in names):
        raise ValueError('Use corruption names, not paths')
    if all((destination / name).exists() for name in names):
        return destination
    archive = root / 'CIFAR-100-C.tar'
    def valid():
        if not archive.exists():
            return False
        with archive.open('rb') as stream:
            return hashlib.file_digest(stream, 'md5').hexdigest() == MD5
    if not valid():
        partial = archive.with_suffix('.download')
        print('Downloading official CIFAR-100-C archive (~2.9 GB)...', flush=True)
        urlretrieve(URL, partial)
        partial.replace(archive)
        if not valid():
            raise ValueError('CIFAR-100-C checksum mismatch; rerun to download again')
    with tarfile.open(archive) as tar:
        for name in names:
            member = tar.getmember(f'CIFAR-100-C/{name}')
            if not member.isfile():
                raise ValueError('Expected a regular array file')
            temporary = destination / (name + '.tmp')
            with tar.extractfile(member) as source, temporary.open('wb') as target:
                shutil.copyfileobj(source, target)
            temporary.replace(destination / name)
    return destination
