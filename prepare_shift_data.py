"""Progress-visible, resumable official corruption download for the Phase 2 notebook."""
import hashlib
from pathlib import Path
import shutil
import tarfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from tqdm.auto import tqdm
from prepare_data import URL, MD5
from shift_data import ALL_CORRUPTIONS


def checksum(path):
    if not Path(path).exists():
        return False
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'md5').hexdigest()==MD5


def prepare(root, corruptions):
    if not set(corruptions)<=set(ALL_CORRUPTIONS):
        raise ValueError('Unknown corruption')
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    destination=root/'CIFAR-100-C';destination.mkdir(exist_ok=True)
    names=['labels.npy']+[f'{c}.npy' for c in corruptions]
    if all((destination/n).exists() for n in names):
        print('Requested corruption arrays already available.')
        return
    archive=root/'CIFAR-100-C.tar'
    if not checksum(archive):
        partial=root/'CIFAR-100-C.tar.part'
        if not checksum(partial):
            offset=partial.stat().st_size if partial.exists() else 0
            headers={'Range':f'bytes={offset}-'} if offset else {}
            try:
                response=urlopen(Request(URL,headers=headers),timeout=120)
            except HTTPError as exc:
                if exc.code!=416:
                    raise
                offset=0
                response=urlopen(URL,timeout=120)
            with response:
                append=offset>0 and response.status==206
                initial=offset if append else 0
                total=int(response.headers.get('Content-Length',0))+initial
                with partial.open('ab' if append else 'wb') as stream, tqdm(total=total or None,initial=initial,unit='B',unit_scale=True,desc='CIFAR-100-C download') as bar:
                    while chunk:=response.read(1024*1024):
                        stream.write(chunk);bar.update(len(chunk))
            if not checksum(partial):
                partial.unlink(missing_ok=True)
                raise ValueError('Archive checksum failed. Rerun the download cell.')
        partial.replace(archive)
    with tarfile.open(archive) as tar:
        for name in tqdm(names,desc='Extracting corruption arrays'):
            target=destination/name
            if target.exists():
                continue
            member=tar.getmember(f'CIFAR-100-C/{name}')
            if not member.isfile():
                raise ValueError('Expected regular array file')
            tmp=target.with_suffix('.tmp')
            with tar.extractfile(member) as source,tmp.open('wb') as output:
                shutil.copyfileobj(source,output)
            tmp.replace(target)
