"""Make a self-contained bilingual viewer from the published summaries."""
from argparse import ArgumentParser
import json
from pathlib import Path

from analysis import ROOT, study


def render():
    data = json.dumps(study(), separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    source = (ROOT/'viewer.html').read_text(encoding='utf-8')
    return source.replace('@@STUDY@@', data)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('local.html'))
    args = parser.parse_args()
    if args.out.suffix.lower() != '.html':
        parser.error('Choose a new HTML file')
    page = render()
    with args.out.open('x',encoding='utf-8',newline='\n') as f:
        f.write(page)
    print(f'Open {args.out} in a browser.')
