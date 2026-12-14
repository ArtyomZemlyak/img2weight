"""Extract only cat & dog test records in original CIFAR binary layout."""
import gzip
import hashlib
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'web/pets/test.gz'
ARCHIVE = ROOT / 'cache/cifar-10-binary.tar.gz'
URL = 'https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz'
MD5 = 'c32a1d4ab5d03f1284b67883e8d87530'


def prepare():
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        urllib.request.urlretrieve(URL, ARCHIVE)
    with ARCHIVE.open("rb") as f:
        if hashlib.file_digest(f, 'md5').hexdigest() != MD5:
            raise ValueError(f'Bad CIFAR-10 archive: {ARCHIVE}')
    with tarfile.open(ARCHIVE, 'r:gz') as f:
        raw = f.extractfile('cifar-10-batches-bin/test_batch.bin').read()
    assert len(raw) == 10000 * 3073
    batch = b''.join(raw[i:i + 3073] for i in range(0,len(raw),3073) if raw[i] in (3,5))
    assert len(batch) == 2000 * 3073 and batch[::3073].count(3) == 1000
    OUT.write_bytes(gzip.compress(batch, compresslevel=6, mtime=0))
    print(hashlib.sha256(batch).hexdigest())


if __name__ == '__main__':
    prepare()
