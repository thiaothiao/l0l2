"""Fetch checksum-pinned Boost headers for the optional cardinality solver."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import tarfile
import urllib.request

URL = 'https://archives.boost.io/release/1.85.0/source/boost_1_85_0.tar.gz'
SHA256 = 'be0d91732d5b0cc6fbb275c7939974457e79b54d6f07ce2e3dfdd68bef883b0b'


def fetch(destination):
    """Extract regular header/license files within the explicitly chosen dependency directory."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / 'boost_1_85_0.tar.gz'
    if not archive.is_file():
        urllib.request.urlretrieve(URL, archive)
    with archive.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if digest != SHA256:
        raise ValueError('Boost archive checksum mismatch; remove the bad archive before retrying')
    marker = destination / 'boost_1_85_0/boost/multiprecision/cpp_int.hpp'
    if not marker.is_file():
        with tarfile.open(archive) as source:
            for member in source:
                if not member.isfile() or not (member.name.startswith('boost_1_85_0/boost/') or member.name == 'boost_1_85_0/LICENSE_1_0.txt'):
                    continue
                target = destination.joinpath(*PurePosixPath(member.name).parts).resolve()
                if not target.is_relative_to(destination):
                    raise ValueError('Archive path escapes dependency directory')
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as content, target.open('wb') as output:
                    while chunk := content.read(1024 * 1024):
                        output.write(chunk)
    print(destination / 'boost_1_85_0')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dest', type=Path, default=Path(__file__).resolve().parents[1] / 'build/cardinality-deps')
    fetch(parser.parse_args().dest)
