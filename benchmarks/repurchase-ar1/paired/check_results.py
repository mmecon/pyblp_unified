"""Recompute the reported comparisons from public records with the standard library."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / 'results'


def rows(name):
    with (DATA / (name + '.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def data(name):
    return json.loads((DATA / (name + '.json')).read_text())


def saving(a, b):
    return 100 * (1 - float(b) / float(a))


def check_pairs(model, entries):
    totals = []
    summaries = {x['state']: x for x in rows('eight_pairs') if x['model'] == model}
    for state, entry in entries.items():
        pairs = entry['costs'] if 'costs' in entry else entry['seconds']
        totals.extend(pairs)
        compare_pairs(pairs, summaries[state])
    elapsed, cpu = compare_pairs(totals, summaries['All'])
    print(f"{model} household update, {len(totals)} pairs, elapsed -{elapsed:.1f}%, "
          f"CPU -{cpu:.1f}%, CPU wins {summaries['All']['CPU_wins']}")


def compare_pairs(pairs, row):
    assert len(pairs) == int(row['number_of_pairs'])
    savings = []
    for i, key in enumerate(('elapsed', 'CPU')):
        times = [(old[i], new[i]) for old, new in pairs]
        old_total, new_total = (sum(x) for x in zip(*times))
        savings.append(saving(old_total, new_total))
        for field, value in [('old_sum_s', old_total), ('new_sum_s', new_total),
                             ('saved_percent', savings[-1]),
                             ('wins', sum(b < a for a, b in times)),
                             ('pair_median_percent', median(saving(a, b) for a, b in times))]:
            assert isclose(value, float(row[key + '_' + field]), abs_tol=1e-10), (row['state'], field)
    return savings


def check():
    if not __debug__:
        raise RuntimeError('Assertions required')
    h = rows('history')
    de = [float(x['seconds']) for x in h if x['series'] == 'later_three']
    us = [float(x['seconds']) for x in h if x['series'] == 'earlier_three']
    early = next(x['seconds'] for x in h if x['run'] == 'fast')
    assert len(de) == len(us) == 3 and max(us) < 120
    print(f'German history, {early} s to {median(de):.2f} s median, -{saving(early,median(de)):.1f}%')
    print(f'Petrin history, {median(us):.2f} s median')
    times = {x['tag']: x for x in rows('timings')}
    for comp in rows('comparison'):
        old, new = times[comp['control']], times[comp['candidate']]
        assert all(old[k] == new[k] for k in ('model', 'iterations', 'objective_calls', 'objective_W2'))
        wall = saving(old['elapsed_seconds'], new['elapsed_seconds'])
        cpu = saving(old['CPU_sum'], new['CPU_sum'])
        assert isclose(wall, float(comp['wall_savings_percent']))
        assert isclose(cpu, float(comp['CPU_savings_percent']))
        print(f"{old['model']} full fit, elapsed -{wall:.1f}%, CPU -{cpu:.1f}%")
    check_pairs('German', data('eight_de')['results'])
    check_pairs('Dynamic Petrin', data('eight_us'))
    for table, count in [('petrin_parameters', 38), ('petrin_micro', 10)]:
        records = rows(table)
        for stage in ['W1', 'W2']:
            selected = [r for r in records if r['stage'] == stage]
            assert len(selected) == count
            for r in selected:
                assert float(r['control']) == float(r['new']) and float(r['difference']) == 0
                if table == 'petrin_parameters':
                    assert float(r['control_se']) == float(r['new_se']) and float(r['se_difference']) == 0
    german = data('german_audit')
    assert german['previous']['trace'] == german['paired']['trace']
    for version in ('previous', 'paired'):
        audit = german[version]
        trace = audit['trace']
        assert trace['identical_path'] and trace['complete_trace_excluding_time']
        assert (trace['evaluation_count'], trace['outer_iterates'], trace['saved_checkpoints']) == (375, 127, 43)
        for stage in ('W1', 'W2'):
            fields = audit['fields'][stage]
            assert len(fields) == 31 and all(x['identical'] and x['gap'] == 0 for x in fields.values())
    print('Published estimates, SEs, micro-moments and German comparison records agree.')


if __name__ == '__main__':
    check()
