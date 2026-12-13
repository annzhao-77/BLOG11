"""Download the three public FRED monthly series and record their provenance."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
RAW.mkdir(parents=True, exist_ok=True)
sources = []
for series in ['INDPRO', 'CPIAUCSL', 'FEDFUNDS']:
    # Download the full series; analysis.py applies the fixed 1985-2007 window.
    url = f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}'
    # curl handles the public download endpoint reliably on this Windows setup.
    data = subprocess.run(['curl', '-f', '-L', '--silent', '--show-error',
                           '--max-time', '45', url], check=True, capture_output=True).stdout
    if not data.startswith(b'observation_date'):
        raise ValueError(f'{series}: expected a FRED CSV, received {data[:80]!r}')
    (RAW / f'{series}.csv').write_bytes(data)
    sources.append({'series': series, 'download_url': url,
                    'source_page': f'https://fred.stlouisfed.org/series/{series}',
                    'retrieved_utc': datetime.now(timezone.utc).isoformat(),
                    'sha256': hashlib.sha256(data).hexdigest()})
    print(f'Saved {series}', flush=True)
(RAW / 'sources.json').write_text(json.dumps(sources, indent=2), encoding='utf-8')
