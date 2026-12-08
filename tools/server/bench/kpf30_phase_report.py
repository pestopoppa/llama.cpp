#!/usr/bin/env python3
"""Join KPF30 mask rows to explicit server phases; never infer a gate verdict.

Input must be the complete ordered server log for one window, captured with
LLAMA_KPF30_MIXED_BLOCKS=1. Unbracketed/ambiguous/failed calls are excluded
and counted. Multiple mask rows per input token (e.g. SWA) remain separate.
"""
import argparse
from collections import Counter, defaultdict
import json
import re

BEGIN = re.compile(r'KPF30_BEGIN call=(\d+) count=(\d+)')
PHASE = re.compile(r'KPF30_PHASE call=(\d+) index=(\d+) seq=(-?\d+) pos=(-?\d+) phase=(prefill|decode|verify|unknown)')
END = re.compile(r'KPF30_END call=(\d+) rc=(-?\d+)')
ROW = re.compile(r'KPF30 row=\d+ seq=(-?\d+) pos=(-?\d+) .*? swa=(-?\d+) .*? live=(\d+) mixed=(\d+) unknown=(\d+) live_unknown=(\d+) invalid_mask=(\d+)')


def analyze(lines):
    diagnostics = Counter()
    aggregates = defaultdict(Counter)
    active = None
    def abandon(reason):
        nonlocal active
        diagnostics[reason] += 1
        active = None
    for line in lines:
        m = BEGIN.search(line)
        if m:
            if active is not None:
                abandon('overlapping_or_truncated_calls')
            active = {'id': int(m[1]), 'expected': int(m[2]), 'phases': {}, 'indexes': set(), 'rows': [], 'bad': False}
            continue
        m = PHASE.search(line)
        if m:
            if active is None or int(m[1]) != active['id']:
                diagnostics['unbracketed_phase'] += 1
                if active is not None: active['bad'] = True
                continue
            idx, key, phase = int(m[2]), (int(m[3]), int(m[4])), m[5]
            if idx in active['indexes'] or key in active['phases'] or idx >= active['expected']:
                active['bad'] = True
            active['indexes'].add(idx)
            active['phases'][key] = phase
            continue
        m = ROW.search(line)
        if m:
            if active is None:
                diagnostics['unbracketed_rows'] += 1
            else:
                active['rows'].append(tuple(map(int, m.groups())))
            continue
        if 'KPF30 row=' in line:
            diagnostics['malformed_rows'] += 1
            if active is not None: active['bad'] = True
            continue
        m = END.search(line)
        if m:
            if active is None or int(m[1]) != active['id']:
                diagnostics['unmatched_end'] += 1
                if active is not None: abandon('mismatched_end_calls')
                continue
            if int(m[2]) != 0:
                abandon('failed_calls')
                continue
            if active['bad'] or active['indexes'] != set(range(active['expected'])):
                abandon('ambiguous_calls')
                continue
            diagnostics['successful_calls'] += 1
            for seq, pos, swa, live, mixed, unknown, live_unknown, invalid in active['rows']:
                phase = active['phases'].get((seq, pos), 'unknown')
                if phase == 'unknown': diagnostics['unclassified_rows'] += 1
                key = f'{phase}:swa={swa}'
                a = aggregates[key]
                a['rows'] += 1
                a['live'] += live
                a['mixed'] += mixed
                a['unknown'] += unknown
                a['live_unknown'] += live_unknown
                a['invalid_mask'] += invalid
            active = None
    if active is not None:
        abandon('overlapping_or_truncated_calls')
    return {'schema': 'epyc.kpf30.phase-report.v1', 'classification': 'diagnostic',
            'diagnostics': dict(diagnostics), 'phase_swa': {k: dict(v) for k, v in sorted(aggregates.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log')
    args = parser.parse_args()
    with open(args.log, encoding='utf-8', errors='replace') as source:
        print(json.dumps(analyze(source), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
