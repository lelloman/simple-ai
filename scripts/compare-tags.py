#!/usr/bin/env python3
"""Compare check-tags-live.py reports against tags-v2 reference tags and each other.

Reference: JSONL rows {"id": ..., "tags": [...]} (the prior tags-v2 results).
Reports: one or more check-tags-live.py --output files, named LABEL=PATH.
Agreement is per site: exact tag-set match, and Jaccard overlap of the sets.
Tags are compared case-insensitively after trimming whitespace.
"""
import argparse
import itertools
import json
import statistics


def tag_set(value):
    if isinstance(value, dict):
        value = value.get('tags', [])
    return frozenset(str(tag).strip().lower() for tag in value or [])


def jaccard(a, b):
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def agreement(left, right):
    """Exact-match rate and mean Jaccard over the IDs both sides have."""
    ids = sorted(left.keys() & right.keys())
    if not ids:
        return {'sites': 0, 'exact': None, 'jaccard': None}
    return {'sites': len(ids),
            'exact': sum(left[i] == right[i] for i in ids) / len(ids),
            'jaccard': statistics.fmean(jaccard(left[i], right[i]) for i in ids)}


def load_report(path):
    report = json.load(open(path))
    tags = {row['id']: tag_set(row['tags']) for row in report['outputs']}
    usage = [row['response'].get('usage', {}) for row in report['outputs']]
    meta = {key: report.get(key) for key in ('model', 'sites', 'sites_per_second', 'input_sha256')}
    meta['mean_prompt_tokens'] = statistics.fmean(u.get('prompt_tokens', 0) for u in usage)
    meta['mean_completion_tokens'] = statistics.fmean(u.get('completion_tokens', 0) for u in usage)
    meta['empty_tag_sets'] = sum(not t for t in tags.values())
    return tags, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', required=True, help='JSONL {id, tags} from tags-v2')
    parser.add_argument('--allowed-tags', help='optional JSON list of the taxonomy; counts tags outside it')
    parser.add_argument('--disagreements', type=int, default=20, help='examples to list per run')
    parser.add_argument('runs', nargs='+', metavar='LABEL=REPORT')
    args = parser.parse_args()
    reference = {}
    for line in open(args.reference):
        if line.strip():
            row = json.loads(line)
            reference[row['id']] = tag_set(row['tags'])
    allowed = {str(t).strip().lower() for t in json.load(open(args.allowed_tags))} if args.allowed_tags else None
    runs = {}
    for spec in args.runs:
        label, _, path = spec.partition('=')
        if not path:
            parser.error(f'expected LABEL=REPORT, got {spec!r}')
        runs[label] = load_report(path)
    hashes = {meta['input_sha256'] for _, meta in runs.values()}
    result = {'warning': 'runs used different inputs' if len(hashes) > 1 else None, 'runs': {}, 'pairs': {}}
    for label, (tags, meta) in runs.items():
        entry = dict(meta, vs_reference=agreement(tags, reference),
                     missing_from_reference=len(tags.keys() - reference.keys()))
        if allowed is not None:
            entry['unknown_tags'] = sorted({t for s in tags.values() for t in s} - allowed)
        entry['disagreements'] = [
            {'id': i, 'reference': sorted(reference[i]), 'run': sorted(tags[i])}
            for i in sorted(tags.keys() & reference.keys()) if tags[i] != reference[i]
        ][:args.disagreements]
        result['runs'][label] = entry
    for (a, (ta, _)), (b, (tb, _)) in itertools.combinations(runs.items(), 2):
        result['pairs'][f'{a} vs {b}'] = agreement(ta, tb)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
