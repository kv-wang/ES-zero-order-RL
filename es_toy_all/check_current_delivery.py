"""Check latest-only delivery, frozen sources, and all local report links."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlparse,unquote
import argparse,hashlib,json

class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':self.links.extend(v for k,v in attrs if k=='href')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path);args=ap.parse_args()
    root=(args.root or Path(__file__).resolve().parent).resolve()
    result=root/'batch_ellipsoid_results';study=result/'relaxed_optimizer'
    assert {p.name for p in result.iterdir()}=={'relaxed_optimizer'}
    audit=json.loads((study/'audit.json').read_text())
    assert audit['status']=='PASS' and audit['primary_runs']==12288 and audit['matched_runs']==9216
    c=json.loads((study/'config.json').read_text())
    for source,digest in c['source_sha256'].items():
        assert hashlib.sha256((root/source).read_bytes()).hexdigest()==digest,source
    frozen=json.loads((study/'frozen.json').read_text())
    assert hashlib.sha256((study/'settings.json').read_bytes()).hexdigest()==frozen['settings_sha256']
    checks=json.loads((study/'checks.json').read_text())
    assert checks['status']=='PASS'
    assert hashlib.sha256((root/'relaxed_alignment_es.py').read_bytes()).hexdigest()==checks['source_sha256']
    pages=[root/'START_HERE.html',study/'report.html']
    checked=0
    for page in pages:
        parser=Links();parser.feed(page.read_text(encoding='utf-8'))
        for href in parser.links:
            u=urlparse(href)
            if u.scheme or not u.path:continue
            dest=(page.parent/unquote(u.path)).resolve()
            assert dest.is_relative_to(root),(page,href)
            if dest.name in {'es_toy_all.zip','ARCHIVE_MANIFEST.json'}:continue
            assert dest.exists(),(page,href)
            checked+=1
    assert (study/'report.html').read_text(encoding='utf-8').count('data:image/png;base64,')==6
    print(json.dumps(dict(status='PASS',root=str(root),primary_runs=12288,matched_runs=9216,
        frozen_sources_valid=True,local_links_checked=checked,latest_results_only=True),ensure_ascii=False))

if __name__=='__main__':main()
