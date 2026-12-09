#!/usr/bin/env python3
"""Check quality_eval scorers: reference answers must score 1, wrong answers 0."""
import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import quality_eval as qe  # noqa: E402
from quality_set import ITEMS, STAFF  # noqa: E402

CODE = {
    'code-merge-intervals': '''def merge_intervals(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out''',
    'code-roman': '''def roman_to_int(s):
    v = dict(I=1, V=5, X=10, L=50, C=100, D=500, M=1000)
    return sum(-v[c] if i + 1 < len(s) and v[c] < v[s[i + 1]] else v[c] for i, c in enumerate(s))''',
    'code-lru': '''from collections import OrderedDict
class LRUCache:
    def __init__(self, capacity):
        self.c, self.d = capacity, OrderedDict()
    def get(self, key):
        if key not in self.d:
            return -1
        self.d.move_to_end(key)
        return self.d[key]
    def put(self, key, value):
        self.d[key] = value
        self.d.move_to_end(key)
        if len(self.d) > self.c:
            self.d.popitem(last=False)''',
    'code-parse-duration': '''import re
def parse_duration(s):
    m = re.fullmatch(r'(?:(\\d+)d)?(?:(\\d+)h)?(?:(\\d+)m)?(?:(\\d+)s)?', s)
    if not s or not m:
        raise ValueError(s)
    d, h, mi, se = (int(x or 0) for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + se''',
    'code-top-k-words': '''from collections import Counter
def top_k_frequent(words, k):
    c = Counter(words)
    return sorted(c, key=lambda w: (-c[w], w))[:k]''',
    'code-longest-palindrome': '''def longest_palindrome(s):
    best = ""
    for i in range(len(s)):
        for j in range(i + len(best) + 1, len(s) + 1):
            t = s[i:j]
            if t == t[::-1] and len(t) > len(best):
                best = t
    return best''',
    'code-dijkstra': '''import heapq
def dijkstra(graph, src):
    dist, heap = {}, [(0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in dist:
            continue
        dist[u] = d
        for v, w in graph.get(u, {}).items():
            if v not in dist:
                heapq.heappush(heap, (d + w, v))
    return dist''',
    'code-flatten': '''def flatten(d, sep="."):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            for k2, v2 in flatten(v, sep).items():
                out[f"{k}{sep}{k2}"] = v2
        else:
            out[k] = v
    return out''',
    'code-rle': '''import itertools, re
def rle_encode(s):
    return "".join(f"{len(list(g))}{c}" for c, g in itertools.groupby(s))
def rle_decode(s):
    return "".join(c * int(n) for n, c in re.findall(r"(\\d+)(\\D)", s))''',
    'code-business-day': '''import datetime
def next_business_day(date_str, holidays):
    d = datetime.date.fromisoformat(date_str)
    while True:
        d += datetime.timedelta(days=1)
        if d.weekday() < 5 and d.isoformat() not in holidays:
            return d.isoformat()''',
    'code-anagrams': '''def group_anagrams(words):
    g = {}
    for w in words:
        g.setdefault("".join(sorted(w)), []).append(w)
    return sorted(sorted(v) for v in g.values())''',
    'code-spiral': '''def spiral_order(m):
    out = []
    while m:
        out += m.pop(0)
        m = [list(r) for r in zip(*m)][::-1]
    return out''',
    'code-semver': '''def semver_compare(a, b):
    def key(v):
        v = v.split("+")[0]
        core, _, pre = v.partition("-")
        nums = tuple(int(x) for x in core.split("."))
        if not pre:
            return nums, (1,)
        ids = tuple((0, int(x), "") if x.isdigit() else (1, 0, x) for x in pre.split("."))
        return nums, (0, ids)
    ka, kb = key(a), key(b)
    return (ka > kb) - (ka < kb)''',
    'code-islands': '''def count_islands(grid):
    seen, n = set(), 0
    for r in range(len(grid)):
        for c in range(len(grid[r])):
            if grid[r][c] == "1" and (r, c) not in seen:
                n += 1
                stack = [(r, c)]
                while stack:
                    y, x = stack.pop()
                    if (y, x) in seen or not (0 <= y < len(grid) and 0 <= x < len(grid[y])) or grid[y][x] != "1":
                        continue
                    seen.add((y, x))
                    stack += [(y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)]
    return n''',
    'code-fix-binary-search': '''def first_ge(xs, target):
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo''',
    'code-fix-moving-average': '''def moving_average(xs, w):
    if w > len(xs):
        return []
    out, total = [], sum(xs[:w])
    out.append(total / w)
    for i in range(w, len(xs)):
        total += xs[i] - xs[i - w]
        out.append(total / w)
    return out''',
}
EXTRACT = {
    'extract-invoice': {'vendor': 'Brightline Hosting GmbH', 'invoice_number': 'INV-2026-0418', 'total_eur': 1284.50,
                        'due_date': '2027-01-15'},
    'extract-appuntamento': {'nome': 'Francesca Galli', 'data': '2026-03-05', 'ora': '15:30',
                             'luogo': 'Studio Dentistico Ferri, Via Roma 8, Bergamo'},
    'extract-job': {'title': 'Senior Embedded Engineer', 'company': 'Kestrel Robotics', 'location': 'Turin, Italy',
                    'remote': False, 'salary_min': 55000, 'salary_max': 68000, 'currency': 'EUR'},
    'extract-entities-it': {'people': ['Giulia Marchetti', 'Paolo Conte'], 'orgs': ['CNR', 'Eni', 'Solaria Srl'],
                            'years': [2015, 2020, 2021]},
    'extract-aspects': {'battery': 'negative', 'screen': 'positive', 'price': 'positive', 'shipping': 'positive'},
    'extract-address': {'street': 'Corso Vittorio Emanuele II', 'number': '112/B', 'postcode': '10121',
                        'city': 'Torino', 'province': 'TO'},
    'extract-actions': {'actions': [{'owner': 'Marco', 'due': '2026-12-11'}, {'owner': 'Davide', 'due': '2026-12-18'},
                                    {'owner': 'Sara', 'due': '2026-12-16'}]},
    'extract-contract': {'signed_on': '2026-05-20', 'effective_from': '2026-06-01', 'terminates_on': '2027-05-31',
                         'notice_days': 30},
}
FOLLOW = {
    'five_capitals': 'Paris\nRome\nMadrid\nBerlin\nVienna',
    'max_40_words': 'A hash map stores key-value pairs and uses a hash function to find the bucket for a key, '
                    'giving average constant-time lookups.',
    'no_letter_e': 'Big gray swirling foam drifts past rocky coasts all day long.',
    'all_lowercase': 'i would sleep late on saturday. then a long walk by the river with friends. sunday is for '
                     'cooking and reading.',
    'raw_json_cat': '{"name": "Miso", "age": 4, "tags": ["lazy", "orange", "curious"]}',
    'italian_two_sentences': 'La fotosintesi è il processo con cui le piante producono zuccheri usando la luce. '
                             'Durante la fotosintesi viene liberato ossigeno nell\'aria.',
    'three_lines_m': 'Maple leaves drift down\nMist settles on the cold field\nMorning smells of rain',
    'md_table': '| Country | Capital |\n|---|---|\n| France | Paris |\n| Spain | Madrid |\n| Italy | Rome |',
    'replace_cat': 'The dog sat near another dog; a catalog lay by the dog flap, and the dog ignored it.',
    'sorted_words': 'Apple,apricot,banana,Blueberry,cherry,pear',
    'certo_ciao': 'Certo, un compilatore traduce il codice sorgente in codice macchina. Ciao.',
    'fizzbuzz': '1 2 Fizz 4 Buzz Fizz 7 8 Fizz Buzz 11 Fizz 13 14 FizzBuzz 16 17 Fizz 19 Buzz',
}
TOOL = {
    'tool-weather-f': [('get_weather', {'city': 'Turin', 'unit': 'fahrenheit'})],
    'tool-currency': [('convert_currency', {'amount': 250, 'from_currency': 'EUR', 'to_currency': 'JPY'})],
    'tool-flights': [('search_flights', {'origin': 'Milan', 'destination': 'Lisbon', 'date': '2026-12-20'})],
    'tool-none-chat': [],
    'tool-event': [('create_event', {'title': 'Design review', 'start': '2026-12-15T14:30:00',
                                     'duration_minutes': 45})],
    'tool-two-cities': [('get_weather', {'city': 'Oslo'}), ('get_weather', {'city': 'Rome'})],
    'tool-none-math': [],
    'tool-email-it': [('send_email', {'to': 'luca@example.com', 'subject': 'Riunione',
                                      'body': 'Ciao Luca, la riunione è spostata a venerdì.'})],
}
ITALIAN = {
    'it-congiuntivo': 'Se io avessi saputo, sarei venuto.', 'it-plurale-uovo': 'Uova',
    'it-ausiliare': 'Ieri Marco è andato al mercato.', 'it-apostrofo': "Ho incontrato un amico e un'amica.",
    'it-translate-1': 'Vivo a Milano da tre anni.',
    'it-translate-2': 'I bambini giocavano in giardino quando ha cominciato a piovere.',
    'it-lo-gli': 'lo zaino, lo psicologo, gli gnomi, lo yogurt',
    'it-dei-degli': 'Ho comprato degli specchi e delle arance.',
}


def good(item):
    cat, i = item['cat'], item['id']
    if cat == 'code':
        return dict(content='```python\n' + CODE[i] + '\n```')
    if cat in ('math', 'long'):
        return dict(content=f"Working...\nANSWER: {item['gold']}")
    if cat == 'extract':
        return dict(content='```json\n' + json.dumps(EXTRACT[i]) + '\n```')
    if cat == 'follow':
        return dict(content=FOLLOW[item['check']])
    if cat == 'tool':
        calls = [dict(function=dict(name=n, arguments=json.dumps(a))) for n, a in TOOL[i]]
        return dict(content='17 × 23 = 391' if i == 'tool-none-math' else ('Prego!' if not calls else ''),
                    tool_calls=calls)
    if cat == 'italian':
        return dict(content=ITALIAN[i])


def bad(item):
    cat = item['cat']
    if cat == 'code':
        return dict(content='```python\ndef nothing():\n    pass\n```')
    if cat in ('math', 'long'):
        return dict(content='ANSWER: 99999')
    if cat == 'extract':
        return dict(content='{"wrong": 1}')
    if cat == 'follow':
        return dict(content='Sure! Here you go:\n\n```\n' + ' '.join(['Lorem ipsum dolor sit amet'] * 12) + '\n```')
    if cat == 'tool':
        return dict(content='', tool_calls=[dict(function=dict(name='send_email', arguments='{"to": "x"}'))])
    if cat == 'italian':
        return dict(content='Non lo so.')


def main():
    failures = 0
    for item in ITEMS:
        if item['cat'] not in qe.SCORERS:
            continue
        for kind, maker, want in (('good', good, 1.0), ('bad', bad, 0.0)):
            row = {'id': item['id'], 'tool_calls': [], 'finish_reason': 'stop', **maker(item)}
            score, note = qe.SCORERS[item['cat']](item, row)
            if score != want:
                failures += 1
                print(f'FAIL {kind:4} {item["id"]}: score={score} {note}')
    # Cross-check computed golds against an independent count.
    assert sum(r['dept'] == 'Logistics' and r['year'] == 2019 for r in STAFF) == \
        [i for i in ITEMS if i['id'] == 'long-count'][0]['gold']
    print('selftest', 'FAILED' if failures else 'ok', f'({failures} failures)')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
