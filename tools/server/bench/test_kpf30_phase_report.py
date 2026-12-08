import unittest
from kpf30_phase_report import analyze


def row(seq, pos, live=3, mixed=1, swa=0):
    return f'KPF30 row=0 seq={seq} pos={pos} n_tokens=2 n_seqs=1 swa={swa} causal=1 n_kv=512 blocks=2 live={live} mixed={mixed} unknown=0 live_unknown=0 invalid_mask=0\n'


class PhaseReport(unittest.TestCase):
    def test_mixed_prefill_and_verify_use_explicit_phases(self):
        text = ['KPF30_BEGIN call=1 count=2\n',
                'KPF30_PHASE call=1 index=0 seq=0 pos=20 phase=prefill\n',
                'KPF30_PHASE call=1 index=1 seq=1 pos=30 phase=verify\n',
                row(1, 30), row(0, 20, 2, 0), 'KPF30_END call=1 rc=0\n']
        result = analyze(text)
        self.assertEqual(result['phase_swa']['verify:swa=0']['mixed'], 1)
        self.assertEqual(result['phase_swa']['prefill:swa=0']['live'], 2)
        self.assertNotIn('decode:swa=0', result['phase_swa'])

    def test_failed_and_duplicate_calls_never_count(self):
        lines = ['KPF30_BEGIN call=1 count=1\n', 'KPF30_PHASE call=1 index=0 seq=0 pos=1 phase=decode\n', row(0, 1), 'KPF30_END call=1 rc=1\n',
                 'KPF30_BEGIN call=2 count=2\n', 'KPF30_PHASE call=2 index=0 seq=0 pos=1 phase=decode\n',
                 'KPF30_PHASE call=2 index=1 seq=0 pos=1 phase=verify\n', row(0, 1), 'KPF30_END call=2 rc=0\n']
        result = analyze(lines)
        self.assertEqual(result['phase_swa'], {})
        self.assertEqual(result['diagnostics']['failed_calls'], 1)
        self.assertEqual(result['diagnostics']['ambiguous_calls'], 1)

    def test_unbracketed_and_missing_phase_remain_unknown(self):
        result = analyze([row(4, 4), 'KPF30_BEGIN call=4 count=1\n', 'KPF30_PHASE call=4 index=0 seq=1 pos=1 phase=decode\n', row(2, 2), 'KPF30_END call=4 rc=0\n'])
        self.assertEqual(result['diagnostics']['unbracketed_rows'], 1)
        self.assertEqual(result['diagnostics']['unclassified_rows'], 1)
        self.assertEqual(result['phase_swa']['unknown:swa=0']['rows'], 1)

    def test_incomplete_call_is_not_scored(self):
        result = analyze(['KPF30_BEGIN call=5 count=1\n', 'KPF30_PHASE call=5 index=0 seq=0 pos=4 phase=verify\n', row(0, 4)])
        self.assertEqual(result['phase_swa'], {})
        self.assertEqual(result['diagnostics']['overlapping_or_truncated_calls'], 1)

    def test_old_or_malformed_mask_row_invalidates_call(self):
        result = analyze(['KPF30_BEGIN call=6 count=1\n', 'KPF30_PHASE call=6 index=0 seq=0 pos=4 phase=verify\n',
                          'KPF30 row=0 seq=0 n_tokens=1 live=1 mixed=0\n', 'KPF30_END call=6 rc=0\n'])
        self.assertEqual(result['phase_swa'], {})
        self.assertEqual(result['diagnostics']['malformed_rows'], 1)
        self.assertEqual(result['diagnostics']['ambiguous_calls'], 1)

if __name__ == '__main__':
    unittest.main()
