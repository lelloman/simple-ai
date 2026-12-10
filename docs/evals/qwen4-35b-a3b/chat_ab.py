#!/usr/bin/env python3
"""Same-workload chat check for one model on an OpenAI-compatible endpoint.

Run once per candidate (e.g. qwen3.6-35b-a3b, then qwen4-35b-a3b) against the
same llama.cpp build and settings, then compare the two summary.json files.
Measures decode tok/s and TTFT, runs known-answer checks, and saves answers to
open-ended prompts for side-by-side human review. Thinking is disabled.
"""
import argparse
import json
import os
import pathlib
import statistics
import time
import urllib.request

SPEED = [
    ('code', 'Write a complete Python implementation of an LRU cache using a dictionary and a doubly linked list. Include get, put, and tests. Explain the complexity.'),
    ('prose', 'Explain how a database transaction provides ACID guarantees, using a bank transfer as an example. Cover isolation levels, write-ahead logging, and crash recovery in detail.'),
    ('json', 'Return only a JSON array of 50 objects. Each object has id (1 through 50), name (item_N), square (id squared), and even (boolean).'),
]
REVIEW = [
    ('rust-bug', 'This Rust function sometimes panics. Find the bug and give a fixed version.\n\n'
     'fn median(v: &mut Vec<i64>) -> f64 {\n    v.sort();\n    let n = v.len();\n'
     '    if n % 2 == 0 { (v[n/2 - 1] + v[n/2]) as f64 / 2.0 } else { v[n/2] as f64 }\n}'),
    ('italian', 'Riassumi in tre frasi, in italiano, i vantaggi e gli svantaggi del lavoro da remoto per un piccolo team di sviluppo.'),
    ('extraction', 'Extract every person, organization and date from this text as JSON with keys people, orgs, dates:\n'
     '"On 3 March 2025 Maria Rossi left Acme Srl to join the Politecnico di Milano, where Luca Bianchi had worked since 2019."'),
    ('reasoning', 'A train leaves at 14:35 and arrives at 17:10 the same day, with a 12-minute stop. What is the moving time in minutes? Answer with the number, then one line of working.'),
]


class Client:
    def __init__(self, url, model, token=None):
        self.url, self.model, self.token = url.rstrip('/') + '/v1/chat/completions', model, token

    def chat(self, prompt, tokens=512, **overrides):
        payload = dict(model=self.model, messages=[dict(role='user', content=prompt)], max_tokens=tokens,
                       temperature=0, seed=7319, stream=True, stream_options={'include_usage': True},
                       chat_template_kwargs={'enable_thinking': False})
        payload.update(overrides)
        headers = {'Content-Type': 'application/json'}
        if self.token:
            headers['Authorization'] = 'Bearer ' + self.token
        req = urllib.request.Request(self.url, json.dumps(payload).encode(), headers=headers)
        start, first, answer, usage, calls = time.monotonic(), None, '', {}, {}
        with urllib.request.urlopen(req, timeout=900) as response:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith('data: ') or line == 'data: [DONE]':
                    continue
                chunk = json.loads(line[6:])
                usage = chunk.get('usage') or usage
                for choice in chunk.get('choices', []):
                    delta = choice.get('delta', {})
                    text = delta.get('content') or ''
                    if (text or delta.get('reasoning_content')) and first is None:
                        first = time.monotonic()
                    answer += text
                    for call in delta.get('tool_calls') or []:
                        item = calls.setdefault(call.get('index', 0), {'name': '', 'arguments': ''})
                        for key in item:
                            item[key] += (call.get('function') or {}).get(key) or ''
        end = time.monotonic()
        n = usage.get('completion_tokens', 0)
        return dict(answer=answer, usage=usage, tool_calls=list(calls.values()), elapsed_s=end - start,
                    ttft_s=first - start if first else None,
                    decode_tps=(n - 1) / (end - first) if first and n > 1 else None)


def parse_json(text):
    text = text.strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip()
    try:
        return json.loads(text)
    except ValueError:
        return None


def checks(client):
    results = []

    def record(name, passed, result):
        results.append(dict(name=name, passed=bool(passed), answer=result['answer'][:500]))

    arith = 'Return only a JSON object with keys sum, product, sorted. sum is 17+25, product is 7*8, sorted is [9,1,4,1] sorted ascending.'
    r = client.chat(arith, 128)
    record('json-arith', parse_json(r['answer']) == {'sum': 42, 'product': 56, 'sorted': [1, 1, 4, 9]}, r)
    r = client.chat('Reply with exactly: BLUE HERON 913.', 32)
    record('exact-echo', r['answer'].strip() == 'BLUE HERON 913.', r)
    filler = '\n'.join(f'Record {i:04d}: normal inventory entry; status pending; location warehouse north.' for i in range(900))
    half = len(filler) // 2
    r = client.chat('Read this inventory and find the special access code.\n' + filler[:half] +
                    '\nSPECIAL ACCESS CODE: HALO-Q4-7319\n' + filler[half:] +
                    '\nReturn only the special access code, with no explanation.', 64)
    record('long-retrieval', r['answer'].strip() == 'HALO-Q4-7319', r)
    tool = {'type': 'function', 'function': {'name': 'lookup_weather', 'description': 'Look up weather for a city',
            'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}
    r = client.chat('Use lookup_weather to get the weather in Rome.', 128, tools=[tool],
                    tool_choice={'type': 'function', 'function': {'name': 'lookup_weather'}})
    record('tool-call', any(c['name'] == 'lookup_weather' and parse_json(c['arguments']) == {'city': 'Rome'}
                            for c in r['tool_calls']), r)
    for i in range(3):
        expected = {'code': f'Q4-{7319 + i}', 'total': 42 + i}
        r = client.chat('Return only this JSON object, unchanged: ' + json.dumps(expected), 64,
                        temperature=0.7, seed=42 + i)
        record(f'sampled-{i}', parse_json(r['answer']) == expected, r)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', required=True, help='OpenAI-compatible base URL, e.g. http://127.0.0.1:18036')
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', required=True, help='new directory for this run')
    parser.add_argument('--token-env', help='environment variable holding a bearer token, if needed')
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--tokens', type=int, default=512)
    args = parser.parse_args()
    client = Client(args.url, args.model, os.environ[args.token_env] if args.token_env else None)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    client.chat('Reply with exactly: Ready.', 16)  # warm-up; excludes cold load
    runs = []
    for repeat in range(args.repeats):
        for name, prompt in SPEED:
            r = client.chat(prompt, args.tokens)
            runs.append(dict(name=name, repeat=repeat, decode_tps=r['decode_tps'], ttft_s=r['ttft_s'],
                             completion_tokens=r['usage'].get('completion_tokens')))
            print(json.dumps(runs[-1]), flush=True)
    filler = '\n'.join(f'Record {i:04d}: normal inventory entry; status pending; location warehouse north.' for i in range(900))
    long = client.chat(filler + '\n\n' + SPEED[0][1], args.tokens)
    review = {name: client.chat(prompt, 1024)['answer'] for name, prompt in REVIEW}
    (out / 'review.json').write_text(json.dumps(review, ensure_ascii=False, indent=2))
    check_results = checks(client)
    summary = dict(model=args.model, url=args.url, runs=runs,
                   median_decode_tps=statistics.median(r['decode_tps'] for r in runs if r['decode_tps']),
                   median_ttft_s=statistics.median(r['ttft_s'] for r in runs if r['ttft_s']),
                   long_prompt=dict(decode_tps=long['decode_tps'], ttft_s=long['ttft_s'],
                                    prompt_tokens=long['usage'].get('prompt_tokens')),
                   checks=check_results, checks_passed=sum(c['passed'] for c in check_results),
                   checks_total=len(check_results))
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k: summary[k] for k in ('model', 'median_decode_tps', 'median_ttft_s',
                                              'long_prompt', 'checks_passed', 'checks_total')}))


if __name__ == '__main__':
    main()
