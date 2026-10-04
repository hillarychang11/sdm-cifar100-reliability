import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import prepare_shift_data as prep


class Response(io.BytesIO):
    def __init__(self,data,status):
        super().__init__(data)
        self.status=status
        self.headers={'Content-Length':str(len(data))}


def archive_bytes():
    stream=io.BytesIO()
    with tarfile.open(fileobj=stream,mode='w') as archive:
        for name,content in [('labels.npy',b'labels'),('gaussian_noise.npy',b'images'),('unused.npy',b'unused')]:
            info=tarfile.TarInfo('CIFAR-100-C/'+name);info.size=len(content)
            archive.addfile(info,io.BytesIO(content))
    return stream.getvalue()


class PrepareShiftTests(unittest.TestCase):
    def test_resumes_download_and_extracts_only_requested_files(self):
        payload=archive_bytes();md5=hashlib.md5(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp,patch.object(prep,'MD5',md5):
            root=Path(tmp)
            (root/'CIFAR-100-C.tar.part').write_bytes(payload[:512])
            def server(request,timeout):
                self.assertEqual(request.headers['Range'],'bytes=512-')
                return Response(payload[512:],206)
            with patch.object(prep,'urlopen',side_effect=server):
                prep.prepare(root,['gaussian_noise'])
            self.assertEqual((root/'CIFAR-100-C'/'gaussian_noise.npy').read_bytes(),b'images')
            self.assertFalse((root/'CIFAR-100-C'/'unused.npy').exists())
            with patch.object(prep,'urlopen',side_effect=AssertionError('Must reuse')):
                prep.prepare(root,['gaussian_noise'])

    def test_restarts_when_server_ignores_range(self):
        payload=archive_bytes()
        with tempfile.TemporaryDirectory() as tmp,patch.object(prep,'MD5',hashlib.md5(payload).hexdigest()):
            root=Path(tmp);(root/'CIFAR-100-C.tar.part').write_bytes(b'old partial bytes')
            with patch.object(prep,'urlopen',return_value=Response(payload,200)):
                prep.prepare(root,['gaussian_noise'])
            self.assertEqual((root/'CIFAR-100-C.tar').read_bytes(),payload)


if __name__=='__main__':unittest.main()
