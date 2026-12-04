"""Load the preview cases and expose only their allowed public state."""
from copy import deepcopy
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path


def load_cases(path=None):
    path = Path(path) if path else Path(__file__).resolve().parents[1] / 'data/cases_preview.json'
    document = json.loads(path.read_text(encoding='utf-8'))
    result = {}
    for case in document['cases']:
        raw = {key:value for key,value in case.items() if key != 'source_sha256'}
        digest = hashlib.sha256(json.dumps(raw, ensure_ascii=False, sort_keys=True,
                                          separators=(',', ':')).encode()).hexdigest()
        if digest != case['source_sha256']:
            raise ValueError('Case checksum mismatch')
        if len(case['history']) != 28 or len(case['demand']) != 11:
            raise ValueError('Unexpected case horizon')
        result[case['case_id']] = case
    return result


def public_view(case, t, history, old_graph):
    """Caller supplies realized public orders/sales, never private demand truth.

    Case identifiers, demand histories, future demand, notices, purchase prices,
    inventory, and realized supply delays are absent from the returned state.
    """
    if not 0 <= t < 8:
        raise ValueError('Only the eight active decision days have graph actions')
    if len(history) != t or any(row['t'] != i for i, row in enumerate(history)):
        raise ValueError('Public history must contain exactly the preceding days')
    public_history = [{key:row[key] for key in ('t', 'order', 'sales')} for row in history]
    return deepcopy({
        't': t, 'weekday': (date.fromisoformat(case['start']) + timedelta(days=t)).weekday(),
        'selling_price': case['prices'][t], 'history': public_history,
        'health': case['public_health'][t], 'old_graph': old_graph,
        'cost': case['cost'], 'add': case['add'], 'delete': case['delete'],
        'allowed': case['allowed'], 'max_edges': case['max_edges'], 'budget': case['budget'],
    })
