#!/usr/bin/env python3
"""Render saved H-chain scope and optimizer reports as a standalone HTML file."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal, localcontext
from html import escape
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trottertracks.h4_search_map_html import FORMULAS, METHODS  # noqa: E402
from trottertracks.rpe_q3_evidence import COMPLETE  # noqa: E402


PASS = 'MODEL_BOUND_MEETS_ADOPTED_THRESHOLD'
FAIL = 'MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD'
STATUS = {
    PASS: '適合', FAIL: '不適合', 'INCONCLUSIVE': '判定保留',
    'INPUT_WAITING': '準備待ち', 'PENDING': '評価待ち', 'IN_PROGRESS': '評価中',
    'COST_PRUNED': '費用で除外', 'TECHNICAL_HOLD': '技術保留', 'UNKNOWN': '状態不明',
    'WAITING_FOR_INPUTS': '入力待ち', 'PBS_BLOCKS_PENDING': 'PBS分割探索に残件あり',
    'USER_REQUESTED_STOP': '利用者指示で停止',
    'GRID_MINIMUM_CONFIRMED': 'グリッド内の最小値を確認',
    'EVALUATED_MINIMUM': '評価済み点での最小値',
    'PROVISIONAL_GRID_MINIMUM': 'グリッド内の暫定最小値',
    'PROVISIONAL_EVALUATED_MINIMUM': '評価済み点での暫定最小値',
    'NO_CONFIRMED_GRID_POINT': '適合点の確定なし',
    'NO_GRID_POINT_MEETS_LIMIT': '適合点なし',
    'MSE_PASS_COST_UNAVAILABLE': 'MSE適合・費用未確定',
}
COLUMNS = ('formula', 'width_over_h', 'p', 'L_D', 'kappa', 'K', 'M')
LABELS = ('公式', 'Δ/h', 'p', 'L_D', 'κ', 'K', 'M')


def read_json(path):
    # Preserve very long integers as decimal strings for display. Ordinary
    # integers (including shot counts) retain their original representation.
    from trottertracks.rpe_saved_report import read_saved_report
    return read_saved_report(path, parse_int=lambda s: s if len(s) > 1000 else int(s))


def show(value):
    if value is None:
        return '—'
    if isinstance(value, dict) and {'numerator', 'denominator'} <= value.keys():
        if value.get('display') and any(str(value[k]).removeprefix('-').startswith('0x') for k in ('numerator', 'denominator')):
            return value['display']
        if str(value['denominator']) == '1':
            return str(value['numerator'])
        return f"{value['numerator']}/{value['denominator']}"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(', ', ': '))
    return str(value)


def bound(value):
    if isinstance(value, dict) and {'numerator', 'denominator'} <= value.keys():
        from trottertracks.rpe_kappa_schedule import approximate_ratio, is_hex_text
        if is_hex_text(value['numerator']) or is_hex_text(value['denominator']):
            number = approximate_ratio(value['numerator'], value['denominator'])
        else:
            with localcontext() as context:
                context.prec = 8
                number = Decimal(value['numerator']) / Decimal(value['denominator'])
        return f'{number:.7E}' if number else '0'
    return show(value)


def label(value):
    return STATUS.get(value, show(value))


def table(headers, rows):
    return ('<div class="scroll"><table><thead><tr>'
            + ''.join(f'<th scope="col">{escape(header)}</th>' for header in headers)
            + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>')


def row(values, attrs=''):
    return '<tr' + attrs + '>' + ''.join(f'<td>{escape(show(value))}</td>' for value in values) + '</tr>'


def point_key(record):
    return tuple(record.get('N_X') or ()), tuple(record.get('N_Y') or ())


def configuration_rows(method):
    """Use saved allocation classifications and any evaluations outside that grid."""
    extra = defaultdict(list)
    for point in method.get('evaluated') or ():
        horizon = point.get('M')
        shots = point.get('N_X') or point.get('N_Y')
        if horizon is None and shots:
            horizon = len(shots) - 1  # The saved votes cover rounds 0 through M.
        extra[point.get('configuration_id'), horizon].append(point)
    for config in method.get('by_configuration') or ():
        info = config.get('configuration') or {}
        match = (config.get('configuration_id'), config.get('M', info.get('M')))
        allocations = list(config.get('allocations') or ())
        seen = {point_key(point) for point in allocations if point.get('status') in COMPLETE}
        for point in extra.get(match, ()):
            if point_key(point) not in seen:
                allocations.append(point)
                seen.add(point_key(point))
        yield config, allocations


def configuration_values(config):
    data = config.get('configuration') or {}
    return [FORMULAS.get(data.get('formula'), data.get('formula')), data.get('width_over_h'),
            data.get('p'), data.get('L_D'), data.get('kappa', data.get('absolute_kappa')),
            data.get('K'), config.get('M', data.get('M'))]


def evaluation_table(points):
    if not points:
        return '<p class="muted">保存された評価なし</p>'
    return table(('k', '判定', 'MSE下界', 'MSE上界', '保存総RZ', 'Xショット', 'Yショット', '出所'),
                 (row((p.get('smallest_grid_k'), label(p.get('status')), bound(p.get('MSE_lower')),
                       bound(p.get('MSE_upper')), p.get('cost'), p.get('N_X'), p.get('N_Y'),
                       p.get('source') or p.get('job') or p.get('evidence'))) for p in points))


def render_method(name, result, scope):
    display_name = METHODS.get(name, name)
    requested = scope.get('methods', {}).get(name, {})
    scope_items = [
        ('公式', [FORMULAS.get(x, x) for x in (requested.get('formulas') or [])]),
        ('Δ/h', requested.get('width_over_h')),
        ('接頭辞', '全範囲' if requested.get('prefixes') == 'all' else requested.get('prefixes')),
        ('κ', requested.get('kappas')),
        ('K', requested.get('K')),
    ]
    details = '<p class="scope">' + '　'.join(
        f'<span><b>{title}</b> {escape(show(value))}</span>' for title, value in scope_items
        if value is not None and value != []) + '</p>'
    lines = []
    totals = Counter()
    prepared = 0
    for config, allocations in configuration_rows(result):
        counts = Counter(p.get('status') or 'UNKNOWN' for p in allocations)
        totals.update(counts)
        points = [p for p in allocations if p.get('status') in COMPLETE]
        needs = config.get('needs') or []
        prepared += int(not needs and bool(allocations) and not counts['INPUT_WAITING'])
        if counts[PASS]:
            state = 'pass'
        elif points:
            state = 'evaluated'
        elif needs or counts['INPUT_WAITING']:
            state = 'input'
        elif counts['TECHNICAL_HOLD'] or counts['UNKNOWN']:
            state = 'hold'
        else:
            state = 'pending'
        cid = show(config.get('configuration_id'))
        values = configuration_values(config)
        best = config.get('best') or {}
        cells = ''.join(f'<td>{escape(show(v))}</td>' for v in
                        (*values, len(points), counts[PASS], best.get('cost'), label(config.get('minimum_status'))))
        status_details = '、'.join(f'{label(k)} {v:,}件' for k, v in sorted(counts.items()))
        summary = '<summary>詳細</summary>' + f'<p>{escape(status_details or "保存された配分なし")}</p>'
        summary += f'<p class="mono">{escape(cid)}</p>'
        if needs:
            summary += f'<p>必要な入力・条件　{escape(show(needs))}</p>'
        summary += evaluation_table(points)
        lines.append(f'<tr data-point data-state="{state}">{cells}<td><details>{summary}</details></td></tr>')

    stats = ''.join(f'<div><strong>{count:,}</strong><span>{title}</span></div>' for title, count in (
        ('収録構成', len(lines)), ('準備済み構成', prepared),
        ('評価済み配分', sum(totals[s] for s in COMPLETE)), ('適合配分', totals[PASS])))
    stop = ' ／ '.join(label(s) for s in dict.fromkeys(
        s for s in (result.get('hchain_search_stop'), result.get('stop_reason')) if s))
    content = f'<section class="method" data-method="{escape(name, quote=True)}"><h3>{escape(display_name)}</h3>{details}'
    content += f'<p class="muted">保存時の状態　{escape(stop or "未記録")}</p><div class="stats">{stats}</div>'
    best = result.get('best')
    if best:
        best_row = (*configuration_values(best), label(best.get('status')),
                    bound(best.get('MSE_upper')), best.get('cost'))
        content += '<h4>保存時点の最良候補</h4>' + table((*LABELS, '判定', 'MSE上界', '保存総RZ'), [row(best_row)])
    else:
        content += '<p class="muted">保存時点の最良候補は未確定です。</p>'
    if lines:
        content += '<h4>構成別の評価範囲と結果</h4>'
        content += table((*LABELS, '評価済み', '適合', '最良点の保存総RZ', '探索判定', '評価記録'), lines)
    else:
        content += '<p class="muted">この結果ファイルには構成別記録がありません。</p>'
    return content + '</section>'


def render_run(path, output, expected_system):
    from trottertracks.rpe_saved_report import saved_report_path
    path = saved_report_path(path)
    run = path.parent
    applied = read_json(run / 'APPLIED_SCOPE.json')
    problem = read_json(run / 'PROBLEM.json')
    binding = problem.get('problem', {}).get('binding', {})
    scope = applied.get('applied', {}).get('requested', {}).get('hchain_scope')
    if not isinstance(scope, dict) or scope.get('system') != expected_system:
        raise ValueError(f'{path}: expected a saved {expected_system} H-chain scope')
    if problem.get('problem', {}).get('system') != expected_system:
        raise ValueError(f'{path}: problem and selected molecule differ')
    if applied['run_id'] != run.name:
        raise ValueError(f'{path}: run directory and saved run ID differ')
    before = path.stat()
    result = read_json(path)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f'{path}: saved result changed while reading')
    saved = datetime.fromtimestamp(before.st_mtime, timezone(timedelta(hours=9))).strftime('%Y-%m-%d %H:%M JST')
    links = ' · '.join(f'<a href="{quote(os.path.relpath(f, output.parent), safe="/")}">{f.name}</a>'
                       for f in (path, run / 'APPLIED_SCOPE.json', run / 'PROBLEM.json'))
    run_fields = (('配置', binding.get('geometry')), ('基底', binding.get('basis')),
                  ('DFランク', binding.get('rank')), ('ランク方針', binding.get('rank_policy', binding.get('df_policy'))),
                  ('h', scope.get('h')), ('M', scope.get('M')),
                  ('エネルギー精度 (Ha)', problem.get('accuracy', {}).get('epsilon_E_decimal')),
                  ('ショット格子', (scope.get('scaled_shots') or {}).get('grid')))
    metadata = ''.join(f'<div><dt>{title}</dt><dd>{escape(show(value))}</dd></div>'
                       for title, value in run_fields if value is not None)
    body = ''.join(render_method(name, entry, scope) for name, entry in result['methods'].items())
    header = (f'<h2>{escape(applied["run_id"])}</h2><p class="muted">結果ファイルの更新　{saved}</p>'
              f'<dl>{metadata}</dl><p class="sources">{links}</p>')
    return f'<article>{header}{body}</article>', set(result['methods'])


def render(system, reports, output):
    if not re.fullmatch(r'H[1-9][0-9]*', system):
        raise ValueError(f'Invalid H-chain molecule: {system}')
    cards, methods = [], set()
    for report in reports:
        card, present = render_run(report, output, system)
        cards.append(card)
        methods.update(present)
    options = ''.join(f'<option value="{escape(m, quote=True)}">{escape(METHODS.get(m, m))}</option>'
                      for m in sorted(methods))
    title = f'{system} RPE 探索マップ'
    return PAGE.replace('<!-- title -->', title).replace('<!-- options -->', options).replace('<!-- runs -->', ''.join(cards))


PAGE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title><!-- title --></title><style>
:root{color-scheme:light;--ink:#17263c;--muted:#52667d;--line:#d7e0ea;--blue:#185cba}
*{box-sizing:border-box}body{background:#f3f6fa;color:var(--ink);margin:0;font:15px/1.55 system-ui,sans-serif}
main{max-width:1440px;padding:28px 20px 64px;margin:auto}h1,h2,h3,h4,p{margin:.55em 0}
h2,.mono{overflow-wrap:anywhere}.mono{font-family:monospace}.muted,dt,.stats span{color:var(--muted)}
article,.filters{background:white;border:1px solid var(--line);border-radius:10px;padding:16px;margin:16px 0}
.filters{display:flex;flex-wrap:wrap;align-items:end;gap:14px}.filters label,summary{font-weight:600}
select,input{display:block;border:1px solid #a7b8cc;border-radius:5px;padding:7px;font:inherit;margin-top:4px}
a{color:var(--blue)}button,summary{cursor:pointer}summary{color:var(--blue)}
dl,.stats{display:flex;flex-wrap:wrap;gap:8px 22px}dd{margin:0;font-weight:600}
.stats{background:#eef4fd;border-radius:7px;padding:10px 14px}.stats strong,.stats span{display:block}
.stats strong{font-size:21px}.method{border-top:1px solid var(--line);margin-top:16px;padding:10px 0}
.scroll{overflow:auto;margin:8px 0;max-height:66vh}table{width:100%;border-collapse:collapse;font-size:13px}
td,th{border:1px solid var(--line);padding:6px 9px;text-align:left;vertical-align:top}
td{overflow-wrap:anywhere}th{position:sticky;top:0;background:#f5f8fc;white-space:nowrap}
[data-state=pass]>td{background:#e9f6ed}[data-state=input]>td{background:#fff7e7}
.scope span{display:inline-block;margin-right:6px}details[open]{min-width:min(680px,65vw)}
[hidden]{display:none!important}
</style></head><body><main>
<h1><!-- title --></h1>
<p>保存済みの探索範囲、構成別の評価、MSE判定、総RZ見積もりを確認できます。</p>
<p class="muted">評価済み件数は保存された構成・ショット配分単位です。MSE上下界は表示用に丸めています。
総RZと最良候補は保存値を掲載しています。条件と原データは各探索の参照リンクから確認できます。</p>
<form class="filters" id="filters" hidden>
<label>方式<select id="method"><option value="">すべて</option><!-- options --></select></label>
<label>評価状況<select id="state"><option value="">すべて</option><option value="pass">適合あり</option>
<option value="evaluated">評価済み・適合なし</option><option value="input">準備待ち</option>
<option value="hold">技術保留・状態不明</option><option value="pending">評価待ち・その他</option></select></label>
<label>Δ/h<input id="width" placeholder="例 2" inputmode="decimal"></label>
<output id="count" aria-live="polite"></output></form>
<!-- runs -->
</main><script>
const filters = document.getElementById('filters');
const method = document.getElementById('method'), state = document.getElementById('state');
const width = document.getElementById('width'), count = document.getElementById('count');
const sections = Array.from(document.querySelectorAll('.method'), section => ({
    section, rows: Array.from(section.querySelectorAll('[data-point]'))
}));
function filter() {
    let visible = 0;
    for (const {section, rows} of sections) {
        section.hidden = Boolean(method.value && method.value !== section.dataset.method);
        for (const row of rows) {
            row.hidden = Boolean((state.value && row.dataset.state !== state.value)
                || (width.value.trim() && row.cells[1].textContent !== width.value.trim()));
            if (!section.hidden && !row.hidden) visible++;
        }
    }
    count.textContent = visible.toLocaleString('ja-JP') + ' 構成を表示';
}
filters.addEventListener('input', filter);
filters.addEventListener('submit', event => event.preventDefault());
filters.hidden = false;
filter();
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--system', required=True, help='e.g. H6 or H8')
    parser.add_argument('--result', type=Path, action='append', required=True,
                        help='Saved ROUND_RESULT.json. Repeat for distinct runs of the same system.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    reports = list(dict.fromkeys(path.resolve() for path in args.result))
    if output.suffix.lower() != '.html' or any(output.is_relative_to(report.parent) for report in reports):
        parser.error('Write an HTML file outside the source run directories.')
    page = render(args.system, reports, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
