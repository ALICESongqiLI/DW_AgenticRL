"""Download official GSM8K JSONL and verify the exact data used in this run."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

EXPECTED = {
    'train': '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465',
    'test': '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14',
}
root = Path(__file__).resolve().parent / 'data'
root.mkdir(exist_ok=True)
for split, expected in EXPECTED.items():
    url = f'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl'
    data = urlopen(url, timeout=60).read()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f'{split}: data checksum mismatch; refusing to write different data')
    (root / f'{split}.jsonl').write_bytes(data)
    print(split, actual)
