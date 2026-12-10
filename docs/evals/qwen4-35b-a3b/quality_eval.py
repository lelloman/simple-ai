#!/usr/bin/env python3
"""Quality comparison harness for quality_set.py.

  run     query one OpenAI-compatible endpoint: 1 greedy pass + N sampled passes
  score   score two or more runs automatically (code runs inside bwrap, no network)
  pack    write a blind pairwise pack for the judged items (+ a separate key)
  unblind combine a verdict file with the key

Thinking is disabled (chat_template_kwargs.enable_thinking=false), as in production.
Sampled passes use Qwen's recommended non-thinking settings for both models.
"""
import argparse
import json
import pathlib
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from quality_set import ITEMS  # noqa: E402

SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5)
MAX_TOKENS = dict(code=1536, judged=1536, long=1024)
BY_ID = {item['id']: item for item in ITEMS}


# ------------------------------------------------------------------ run
def query(url, model, item, sampled, seed):
    body = dict(model=model, messages=[dict(role='user', content=item['prompt'])],
                max_tokens=MAX_TOKENS.get(item['cat'], 768), stream=False,
                chat_template_kwargs={'enable_thinking': False})
    body.update(SAMPLING if sampled else dict(temperature=0))
    body['seed'] = seed
    if item.get('tools'):
        body.update(tools=item['tools'], tool_choice='auto', parallel_tool_calls=True)
    req = urllib.request.Request(url.rstrip('/') + '/v1/chat/completions', json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as response:
        data = json.load(response)
    choice = data['choices'][0]
    msg = choice['message']
    return dict(id=item['id'], content=msg.get('content') or '', tool_calls=msg.get('tool_calls') or [],
                finish_reason=choice.get('finish_reason'), usage=data.get('usage', {}),
                seconds=time.monotonic() - start)


def cmd_run(args):
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    passes = [('greedy', False, 0)] + [(f's{i}', True, i) for i in range(1, args.samples + 1)]
    for name, sampled, seed in passes:
        with open(out / f'{name}.jsonl', 'w') as handle:
            for item in ITEMS:
                if sampled and item['cat'] == 'judged':
                    continue  # judged items are compared on the greedy pass only
                row = query(args.url, args.model, item, sampled, seed)
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                handle.flush()
                print(name, item['id'], row['finish_reason'], f"{row['seconds']:.1f}s", flush=True)
    (out / 'meta.json').write_text(json.dumps(dict(model=args.model, url=args.url, sampling=SAMPLING,
                                                   samples=args.samples), indent=2))


# ------------------------------------------------------------------ helpers
def norm(text):
    text = str(text).replace('’', "'").replace('‘', "'").casefold()
    return re.sub(r'\s+', ' ', text).strip().strip('.').strip()


def strip_fences(text):
    match = re.search(r'```(?:json|python|py)?\s*\n(.*?)```', text, re.S)
    return match.group(1) if match else text.strip()


def parse_json(text):
    try:
        return json.loads(strip_fences(text))
    except ValueError:
        match = re.search(r'\{.*\}', text, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except ValueError:
                return None
    return None


def to_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = re.sub(r'(?<=\d),(?=\d{3}\b)', '', str(value))
    match = re.search(r'-?\d+(?:\.\d+)?', text)
    return float(match.group(0)) if match else None


def answer_line(text):
    text = re.sub(r'\\d?frac\{(\d+)\}\{(\d+)\}', r'\1/\2', text.replace('**', ''))
    found = re.findall(r'ANSWER:\s*(.+)', text)
    return found[-1].strip().strip('$`').replace('\\(', '').replace('\\)', '').strip() if found else None


# ------------------------------------------------------------------ scorers (return 0..1 and a note)
def score_code(item, row):
    blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', row['content'], re.S)
    code = max(blocks, key=len) if blocks else row['content']
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / 't.py'
        path.write_text(code + '\n\n' + item['tests'])
        cmd = ['bwrap', '--ro-bind', '/usr', '/usr', '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64',
               '/lib64', '--symlink', 'usr/bin', '/bin', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
               '--ro-bind', str(path), '/tmp/t.py', '--unshare-all', '--die-with-parent',
               'python3', '-I', '/tmp/t.py']
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return 0.0, 'timeout'
    if result.returncode == 0:
        return 1.0, ''
    return 0.0, (result.stderr.strip().splitlines() or ['fail'])[-1][:160]


def score_answer(item, row):
    line = answer_line(row['content'])
    if line is None:
        return 0.0, 'no ANSWER line'
    gold = item['gold']
    if isinstance(gold, str) and '/' in gold:
        ok = re.sub(r'\s', '', line).startswith(gold)
    elif isinstance(gold, str):
        ok = norm(gold) in norm(line).split() or norm(line) == norm(gold) or norm(line).startswith(norm(gold))
    else:
        value = to_number(line)
        ok = value is not None and abs(value - gold) <= 0.01
    return float(ok), '' if ok else f'answered {line[:60]!r}, gold {gold!r}'


def field_ok(item, key, gold, got):
    if any(got is not None and norm(got) == norm(alt) for alt in (item.get('alts') or {}).get(key, [])):
        return True
    loose = (item.get('loose') or {}).get(key)
    if loose:
        return got is not None and all(any(alt in norm(got) for alt in group) for group in loose)
    if key in (item.get('sets') or []):
        return isinstance(got, list) and {norm(x) for x in got} == {norm(x) for x in gold}
    if isinstance(gold, bool):
        return got is gold
    if isinstance(gold, (int, float)):
        value = to_number(got)
        return value is not None and abs(value - gold) <= 0.01
    if isinstance(gold, list):
        return isinstance(got, list) and json.dumps([{k: norm(v) for k, v in d.items()} for d in gold]) == \
            json.dumps([{k: norm(v) for k, v in d.items()} if isinstance(d, dict) else d for d in got])
    return got is not None and norm(got) == norm(gold)


def score_extract(item, row):
    data = parse_json(row['content'])
    if not isinstance(data, dict):
        return 0.0, 'no JSON object'
    wrong = [k for k, g in item['gold'].items() if not field_ok(item, k, g, data.get(k))]
    return 1 - len(wrong) / len(item['gold']), ', '.join(f'{k}={data.get(k)!r}' for k in wrong)[:200]


CAPITALS = {'amsterdam', 'andorra la vella', 'athens', 'belgrade', 'berlin', 'bern', 'bratislava', 'brussels',
            'bucharest', 'budapest', 'chisinau', 'chișinău', 'copenhagen', 'dublin', 'helsinki', 'kyiv', 'kiev',
            'lisbon', 'ljubljana', 'london', 'luxembourg', 'madrid', 'minsk', 'monaco', 'moscow', 'oslo', 'paris',
            'podgorica', 'prague', 'pristina', 'reykjavik', 'reykjavík', 'riga', 'rome', 'san marino', 'sarajevo',
            'skopje', 'sofia', 'stockholm', 'tallinn', 'tirana', 'vaduz', 'valletta', 'vatican city', 'vienna',
            'vilnius', 'warsaw', 'zagreb'}


def lines(text):
    return [l.strip() for l in text.strip().splitlines() if l.strip()]


def follow_check(check, text):
    t = text.strip()
    words = re.findall(r"[\w']+", t)
    if check == 'five_capitals':
        ls = lines(t)
        return len(ls) == 5 and all(norm(l) in CAPITALS for l in ls)
    if check == 'max_40_words':
        return 5 <= len(words) <= 40
    if check == 'no_letter_e':
        return 'e' not in t.lower() and len(words) >= 8
    if check == 'all_lowercase':
        return t == t.lower() and len(words) >= 15
    if check == 'raw_json_cat':
        if '```' in t:
            return False
        try:
            d = json.loads(t)
        except ValueError:
            return False
        return (isinstance(d, dict) and set(d) == {'name', 'age', 'tags'} and isinstance(d['name'], str)
                and isinstance(d['age'], int) and not isinstance(d['age'], bool) and isinstance(d['tags'], list)
                and len(d['tags']) == 3 and all(isinstance(x, str) for x in d['tags']))
    if check == 'italian_two_sentences':
        sentences = [s for s in re.split(r'(?<=[.!?])\s+', t) if s.strip()]
        italian = sum(w.lower() in {'la', 'il', 'che', 'di', 'è', 'e', 'delle', 'le', 'una', 'un'} for w in words)
        return len(sentences) == 2 and t[-1] in '.!?' and italian >= 3
    if check == 'three_lines_m':
        ls = [l.lstrip('*_"\'> ') for l in lines(t)]
        return len(ls) == 3 and all(l[:1].lower() == 'm' for l in ls)
    if check == 'md_table':
        ls = lines(t)
        if not ls or not all(l.startswith('|') for l in ls):
            return False
        cells = [[c.strip().strip('*') for c in l.strip('|').split('|')] for l in ls]
        cells = [c for c in cells if not all(set(x) <= set('-: ') for x in c)]
        return [[norm(x) for x in c] for c in cells] == [['country', 'capital'], ['france', 'paris'],
                                                          ['spain', 'madrid'], ['italy', 'rome']]
    if check == 'replace_cat':
        return t == 'The dog sat near another dog; a catalog lay by the dog flap, and the dog ignored it.'
    if check == 'sorted_words':
        return t == 'Apple,apricot,banana,Blueberry,cherry,pear'
    if check == 'certo_ciao':
        return t.startswith('Certo,') and t.endswith('Ciao.')
    if check == 'fizzbuzz':
        return t == ' '.join('FizzBuzz' if n % 15 == 0 else 'Fizz' if n % 3 == 0 else 'Buzz' if n % 5 == 0
                             else str(n) for n in range(1, 21))
    raise KeyError(check)


def score_follow(item, row):
    ok = follow_check(item['check'], row['content'])
    return float(ok), '' if ok else repr(row['content'][:120])


def arg_ok(spec, got):
    if got is None:
        return False
    if isinstance(spec, str) and spec.startswith('contains:'):
        return spec[9:] in norm(got)
    if isinstance(spec, str) and spec.startswith('prefix:'):
        return norm(got).startswith(spec[7:])
    for accepted in spec:
        if isinstance(accepted, (int, float)):
            if to_number(got) is not None and abs(to_number(got) - accepted) <= 0.01:
                return True
        elif norm(got).strip('\'"') == accepted:
            return True
    return False


def score_tool(item, row):
    calls = []
    for call in row['tool_calls']:
        fn = call.get('function', {})
        try:
            calls.append((fn.get('name'), json.loads(fn.get('arguments') or '{}')))
        except ValueError:
            return 0.0, 'unparseable arguments'
    expect = item['expect']
    if not expect:
        ok = not calls and (not item.get('content_must') or item['content_must'] in row['content'])
        return float(ok), '' if ok else f'calls={calls} content={row["content"][:80]!r}'
    remaining = list(calls)
    for name, args in expect:
        match = next((c for c in remaining if c[0] == name and all(arg_ok(s, c[1].get(k)) for k, s in args.items())),
                     None)
        if match is None:
            return 0.0, f'missing {name}; got {calls}'[:200]
        remaining.remove(match)
    return (0.0, f'extra calls {remaining}'[:200]) if remaining else (1.0, '')


def score_italian(item, row):
    text = norm(row['content'])
    missing = [g[0] for g in item['must'] if not any(norm(alt) in text for alt in g)]
    bad = [b for b in item['must_not'] if norm(b) in text]
    ok = not missing and not bad
    return float(ok), '' if ok else f'missing={missing} forbidden={bad} got={row["content"][:100]!r}'


SCORERS = dict(code=score_code, math=score_answer, long=score_answer, extract=score_extract,
               follow=score_follow, tool=score_tool, italian=score_italian)


def load_run(path):
    path = pathlib.Path(path)
    passes = {}
    for file in sorted(path.glob('*.jsonl')):
        passes[file.stem] = {json.loads(l)['id']: json.loads(l) for l in file.open() if l.strip()}
    return passes


def cmd_score(args):
    runs = {}
    for spec in args.runs:
        label, _, path = spec.partition('=')
        runs[label] = load_run(path)
    cats = [c for c in dict.fromkeys(i['cat'] for i in ITEMS) if c in SCORERS]
    table, per_item = {}, {}
    for label, passes in runs.items():
        for pname, rows in passes.items():
            for item in ITEMS:
                if item['cat'] not in SCORERS or item['id'] not in rows:
                    continue
                score, note = SCORERS[item['cat']](item, rows[item['id']])
                if rows[item['id']]['finish_reason'] == 'length':
                    note = ('[truncated] ' + note).strip()
                per_item.setdefault(item['id'], {}).setdefault(label, {})[pname] = (score, note)
    report = dict(categories={}, items={})
    for label in runs:
        for cat in cats + ['ALL']:
            ids = [i['id'] for i in ITEMS if (cat == 'ALL' and i['cat'] in SCORERS) or i['cat'] == cat]
            greedy = [per_item[i][label]['greedy'][0] for i in ids if 'greedy' in per_item.get(i, {}).get(label, {})]
            sampled = {}
            for i in ids:
                for pname, (score, _) in per_item.get(i, {}).get(label, {}).items():
                    if pname != 'greedy':
                        sampled.setdefault(pname, []).append(score)
            pass_means = [sum(v) / len(v) for v in sampled.values()]
            report['categories'].setdefault(cat, {})[label] = dict(
                n=len(ids), greedy=round(sum(greedy) / len(greedy), 3) if greedy else None,
                sampled_mean=round(sum(pass_means) / len(pass_means), 3) if pass_means else None,
                sampled_range=[round(min(pass_means), 3), round(max(pass_means), 3)] if pass_means else None)
    for item_id, by_label in per_item.items():
        means = {l: sum(s for s, _ in p.values()) / len(p) for l, p in by_label.items()}
        if len(set(round(m, 3) for m in means.values())) > 1 or any(m < 1 for m in means.values()):
            report['items'][item_id] = {l: dict(mean=round(means[l], 2),
                                                notes=sorted({n for _, n in p.values() if n})[:3])
                                        for l, p in by_label.items()}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.table:
        labels = list(runs)
        print('\n| Category | n | ' + ' | '.join(f'{l} greedy | {l} sampled (range)' for l in labels) + ' |')
        print('|---|---:|' + '---:|---:|' * len(labels))
        for cat, by in report['categories'].items():
            cells = []
            for l in labels:
                c = by[l]
                cells += [f"{c['greedy']:.0%}", f"{c['sampled_mean']:.0%} ({c['sampled_range'][0]:.0%}–"
                          f"{c['sampled_range'][1]:.0%})" if c['sampled_mean'] is not None else '-']
            print(f"| {cat} | {by[labels[0]]['n']} | " + ' | '.join(cells) + ' |')


# ------------------------------------------------------------------ blind pairwise pack
def cmd_pack(args):
    a_label, _, a_path = args.a.partition('=')
    b_label, _, b_path = args.b.partition('=')
    a_rows, b_rows = load_run(a_path)['greedy'], load_run(b_path)['greedy']
    rng = random.Random(args.seed)
    key, parts = {}, []
    for item in ITEMS:
        if item['cat'] != 'judged':
            continue
        pair = [(a_label, a_rows[item['id']]['content']), (b_label, b_rows[item['id']]['content'])]
        rng.shuffle(pair)
        key[item['id']] = {'A': pair[0][0], 'B': pair[1][0]}
        parts.append(f"## {item['id']}\n\n### Prompt\n\n{item['prompt']}\n\n### Response A\n\n{pair[0][1]}\n\n"
                     f"### Response B\n\n{pair[1][1]}\n")
    pathlib.Path(args.pack).write_text('\n---\n\n'.join(parts))
    pathlib.Path(args.key).write_text(json.dumps(key, indent=2))


def cmd_unblind(args):
    key = json.loads(pathlib.Path(args.key).read_text())
    verdicts = json.loads(pathlib.Path(args.verdicts).read_text())
    tally = {}
    for item_id, verdict in verdicts.items():
        winner = 'tie' if verdict['winner'] == 'tie' else key[item_id][verdict['winner']]
        tally[winner] = tally.get(winner, 0) + 1
        print(f"{item_id:28} {winner:10} {verdict.get('reason', '')}")
    print(json.dumps(tally))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    p.add_argument('--url', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--samples', type=int, default=3)
    p = sub.add_parser('score')
    p.add_argument('--table', action='store_true')
    p.add_argument('runs', nargs='+', metavar='LABEL=RUN_DIR')
    p = sub.add_parser('pack')
    p.add_argument('--a', required=True, metavar='LABEL=RUN_DIR')
    p.add_argument('--b', required=True, metavar='LABEL=RUN_DIR')
    p.add_argument('--pack', required=True)
    p.add_argument('--key', required=True)
    p.add_argument('--seed', type=int, default=20261209)
    p = sub.add_parser('unblind')
    p.add_argument('--key', required=True)
    p.add_argument('--verdicts', required=True, help='JSON {item_id: {"winner": "A"|"B"|"tie", "reason": ...}}')
    args = parser.parse_args()
    dict(run=cmd_run, score=cmd_score, pack=cmd_pack, unblind=cmd_unblind)[args.cmd](args)


if __name__ == '__main__':
    main()
