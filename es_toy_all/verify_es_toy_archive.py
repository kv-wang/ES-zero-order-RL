"""Verify archive membership and SHA256 against both ZIP and delivered files."""
from pathlib import Path
import argparse,hashlib,json,zipfile

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path)
    args=parser.parse_args();root=(args.root or Path(__file__).resolve().parent).resolve()
    manifest=root/'ARCHIVE_MANIFEST.json';archive=root/'es_toy_all.zip'
    data=json.loads(manifest.read_text(encoding='utf-8'));records=data['files']
    expected={r['path'] for r in records}|{'ARCHIVE_MANIFEST.json'}
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and not p.is_symlink() and p not in [archive,root/'es_toy_all.zip.tmp']}
    assert actual==expected,('Folder differs from manifest',actual^expected)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==expected
        assert z.read('ARCHIVE_MANIFEST.json')==manifest.read_bytes()
        for r in records:
            p=(root/r['path']).resolve();assert p.is_relative_to(root)
            disk=p.read_bytes();packed=z.read(r['path'])
            assert len(disk)==len(packed)==r['bytes'],r['path']
            assert hashlib.sha256(disk).hexdigest()==hashlib.sha256(packed).hexdigest()==r['sha256'],r['path']
    print(json.dumps(dict(status='PASS',root=str(root),verified_files=len(records),zip_entries=len(expected),
                         zip_MB=round(archive.stat().st_size/1e6,2),all_file_bytes_match=True),ensure_ascii=False))

if __name__=='__main__':main()
