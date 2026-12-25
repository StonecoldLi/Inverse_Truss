"""S3-01 v1.0 / offline crosswalk check. Does not revalidate the external article content."""
from pathlib import Path
import csv
import hashlib
import re
from collections import Counter

work = Path(__file__).resolve().parent
base = work.parents[1] / '前期思考'
names = [
    'ver_1/idea.md', 'ver_1/网架损伤反演_文献对照与创新建议.md',
    'ver_2/大纲与ver1综合审查及创新研究方案.md', 'ver_2/Elsevier_相关文献深度对照表.md',
]
texts = {}
for key in names:
    data = (base / key).read_bytes()
    texts[key] = data.decode('utf-8-sig').splitlines()
    print(key, hashlib.sha256(data).hexdigest())
with (work / 'references.csv').open(encoding='utf-8-sig', newline='') as fh:
    rows = list(csv.DictReader(fh))
assert len(rows) == len({r['ref_id'] for r in rows}) == 46
mapped = {}
for r in rows:
    assert None not in r and len(r) == 16
    for source in r['建议来源与行号'].split(' | '):
        f, nums = source.split('#L')
        for num in nums.split(',L'):
            i = int(num)
            assert 0 < i <= len(texts[f])
            s = texts[f][i - 1]
            if f in (names[1], names[3]):
                assert r['原列DOI或键'] in s, (source, r['ref_id'])
            if f == names[3]:
                assert '**' + r['ref_id'].rstrip('abc') + '**' in s
            mapped.setdefault((f, i), set()).add(r['原列DOI或键'])
    if r['ref_id'] != 'U140':
        assert r['公开核对页'].startswith('https://')
for name, lines in texts.items():
    for i, line in enumerate(lines, 1):
        ids = set(re.findall(r'10\.\d{4,6}/[A-Za-z0-9._/-]+|sysId=300340', line))
        assert ids <= mapped.get((name, i), set()), (name, i, ids)
keys = {r['复核DOI或键'] for r in rows if r['ref_id'] not in ['U140','V155']}
assert len(keys) == 44 and sum(i.startswith('10.') for i in keys) == 43
assert {r['ref_id'] for r in rows if r['原列DOI或键'] != r['复核DOI或键']} == {'L19b', 'U140'}
print('OK: 43 DOI + 1 thesis + 1 lecture + 1 unresolved lead. Local source lines and identifier coverage only.')
print(Counter(r['最高可见证据'] for r in rows))
