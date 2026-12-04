"""Refresh a complete archive of this delivery folder (excluding the archive itself).

Run from anywhere: python "/path/to/es toy/update_es_toy_archive.py"
Use --root only when preparing a staged copy before delivery.
"""
from pathlib import Path
import argparse,hashlib,json,zipfile
from datetime import datetime,timezone


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path)
    args=parser.parse_args();root=(args.root or Path(__file__).resolve().parent).resolve()
    archive=root/'es_toy_all.zip';temporary=root/'es_toy_all.zip.tmp';manifest=root/'ARCHIVE_MANIFEST.json'
    assert archive.parent==temporary.parent==manifest.parent==root
    excluded={archive,temporary,manifest}
    paths=sorted(p for p in root.rglob('*') if p.is_file() and not p.is_symlink() and p not in excluded)
    records=[]
    for p in paths:
        assert p.resolve().is_relative_to(root)
        records.append(dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,
                            sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    manifest.write_text(json.dumps(dict(updated_utc=datetime.now(timezone.utc).isoformat(),
        archive=archive.name,files=records,archive_note='Includes every regular non-symlink file plus this manifest; excludes its own ZIP and temporary ZIP.'),
        ensure_ascii=False,indent=2),encoding='utf-8')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in paths+[manifest]:z.write(p,p.relative_to(root))
    with zipfile.ZipFile(temporary) as z:
        bad=z.testzip()
        if bad is not None:raise RuntimeError(f'ZIP integrity failure: {bad}')
        assert len(z.namelist())==len(paths)+1
    temporary.replace(archive)
    print(json.dumps(dict(archive=str(archive),included_files=len(paths)+1,
                          size_MB=round(archive.stat().st_size/1e6,2),integrity='PASS'),ensure_ascii=False))


if __name__=='__main__':main()
