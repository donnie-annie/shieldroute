import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[3]
MACRO = ROOT / 'macro'
EV = MACRO / 'analysis' / 'effect_validation'
MAINT = MACRO / 'analysis' / 'maintenance'
DOCS = MACRO / 'docs' / 'maintenance'
FIG_DIR = DOCS / 'figures'

RAW_SCORE_CSV = EV / 'risk_shield_policy_nearmiss_mixed_raw_calibration_500x2_raw_scores.csv'

COUNTERFACTUAL_SPECS = [
    {
        'setting': 'BA hard pressure',
        'paired_stats': EV / 'trace_harder_ba300_c6_b3_d045_pure_vs_shield_paired_stats_500x5.csv',
        'shield_eval': EV / 'trace_harder_ba300_c6_b3_d045_shield_minrisk_500x5.csv',
    },
    {
        'setting': 'Waxman hard pressure',
        'paired_stats': EV / 'trace_harder_waxman300_c6_b3_d045_pure_vs_shield_paired_stats_500x5.csv',
        'shield_eval': EV / 'trace_harder_waxman300_c6_b3_d045_shield_minrisk_500x5.csv',
    },
]

CASE_JSONS = [
    EV / 'risk_shield_policy_nearmiss_mixed_ba_selected_risk_cases_500x2.json',
    EV / 'risk_shield_ba_selected_risk_cases_500x2.json',
]

DIST_CSV_OUT = MAINT / 'risk_shield_selected_action_risk_distribution.csv'
COUNTERFACTUAL_CSV_OUT = MAINT / 'risk_shield_override_counterfactual.csv'
NEARMISS_CSV_OUT = MAINT / 'risk_shield_nearmiss_cases.csv'
JSON_OUT = MAINT / 'risk_shield_mechanism_evidence.json'
MD_OUT = DOCS / 'RISK_SHIELD_MECHANISM_EVIDENCE.md'

FIG_DIST = FIG_DIR / 'fig_risk_shield_selected_action_distribution.png'
FIG_COUNTERFACTUAL = FIG_DIR / 'fig_risk_shield_override_counterfactual.png'
FIG_NEARMISS = FIG_DIR / 'fig_risk_shield_nearmiss_cases.png'
FIG_NEARMISS_PDF = FIG_DIR / 'fig_risk_shield_nearmiss_cases.pdf'

THRESHOLD = 0.95


def parse_float(value, default=0.0):
    if value in (None, ''):
        return default
    return float(value)


def parse_int(value, default=0):
    if value in (None, ''):
        return default
    return int(float(value))


def pct(value):
    return float(value) * 100.0


def fmt_pct(value):
    return f'{pct(value):.2f}%'


def fmt_pp(value):
    sign = '+' if value >= 0 else ''
    return f'{sign}{pct(value):.2f} pp'


def rel(path):
    return path.relative_to(ROOT).as_posix()


def percentile(values, q):
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=float), q))


def load_raw_scores():
    rows = []
    with RAW_SCORE_CSV.open(newline='') as handle:
        for row in csv.DictReader(handle):
            rows.append({
                'topology': row['topology'],
                'seed': parse_int(row['seed']),
                'task_id': parse_int(row['task_id']),
                'step_idx': parse_int(row['step_idx']),
                'score': parse_float(row['score']),
                'label': parse_float(row['label']),
                'invalid_action': str(row.get('invalid_action', '')).lower() == 'true',
                'candidate_count': parse_int(row.get('candidate_count')),
                'legal_count': parse_int(row.get('legal_count')),
            })
    return rows


def summarize_raw_scores(rows):
    by_topology = defaultdict(list)
    for row in rows:
        by_topology[row['topology']].append(row)

    summaries = []
    for topology in sorted(by_topology):
        group = by_topology[topology]
        scores = [row['score'] for row in group]
        labels = [row['label'] >= 0.5 for row in group]
        predictions = [row['score'] >= THRESHOLD for row in group]
        positives = sum(labels)
        predicted = sum(predictions)
        tp = sum(1 for label, pred in zip(labels, predictions) if label and pred)
        fp = sum(1 for label, pred in zip(labels, predictions) if (not label) and pred)
        fn = sum(1 for label, pred in zip(labels, predictions) if label and (not pred))
        tn = sum(1 for label, pred in zip(labels, predictions) if (not label) and (not pred))
        summaries.append({
            'topology': topology,
            'samples': len(group),
            'true_risk_rate': positives / max(1, len(group)),
            'predicted_risk_rate_at_095': predicted / max(1, len(group)),
            'precision_at_095': tp / max(1, tp + fp),
            'recall_at_095': tp / max(1, tp + fn),
            'fpr_at_095': fp / max(1, fp + tn),
            'score_mean': float(np.mean(scores)) if scores else 0.0,
            'score_median': percentile(scores, 50),
            'score_p90': percentile(scores, 90),
            'score_p95': percentile(scores, 95),
            'score_p99': percentile(scores, 99),
            'share_score_ge_050': sum(1 for score in scores if score >= 0.50) / max(1, len(scores)),
            'share_score_ge_080': sum(1 for score in scores if score >= 0.80) / max(1, len(scores)),
            'share_score_ge_095': sum(1 for score in scores if score >= 0.95) / max(1, len(scores)),
            'invalid_action_rate': sum(1 for row in group if row['invalid_action']) / max(1, len(group)),
        })
    return summaries


def write_distribution_csv(rows):
    fields = [
        'topology',
        'samples',
        'true_risk_rate',
        'predicted_risk_rate_at_095',
        'precision_at_095',
        'recall_at_095',
        'fpr_at_095',
        'score_mean',
        'score_median',
        'score_p90',
        'score_p95',
        'score_p99',
        'share_score_ge_050',
        'share_score_ge_080',
        'share_score_ge_095',
        'invalid_action_rate',
    ]
    MAINT.mkdir(parents=True, exist_ok=True)
    with DIST_CSV_OUT.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_one_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def parse_fail_reasons(text):
    if not text:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return {str(key): int(value) for key, value in data.items()}


def load_counterfactual_rows():
    rows = []
    for spec in COUNTERFACTUAL_SPECS:
        paired = read_one_csv(spec['paired_stats'])[0]
        shield = read_one_csv(spec['shield_eval'])[0]
        base_fail = parse_fail_reasons(paired.get('base_fail_reasons', ''))
        shield_fail = parse_fail_reasons(paired.get('shield_fail_reasons', ''))
        all_fail_keys = sorted(set(base_fail) | set(shield_fail))
        fail_delta = {
            key: shield_fail.get(key, 0) - base_fail.get(key, 0)
            for key in all_fail_keys
        }
        rows.append({
            'setting': spec['setting'],
            'topology': paired['topology'],
            'paired_runs': parse_int(paired['paired_runs']),
            'base_success_rate': parse_float(paired['base_mean']),
            'shield_success_rate': parse_float(paired['shield_mean']),
            'delta_success_rate': parse_float(paired['delta_mean']),
            'delta_ci95_low': parse_float(paired['delta_ci95_low']),
            'delta_ci95_high': parse_float(paired['delta_ci95_high']),
            'positive_seed_pairs': parse_int(paired['positive_seed_pairs']),
            'negative_seed_pairs': parse_int(paired['negative_seed_pairs']),
            'zero_seed_pairs': parse_int(paired['zero_seed_pairs']),
            'effect_label': paired.get('effect_label', ''),
            'shield_override_ratio': parse_float(shield.get('shield_override_ratio_mean')),
            'true_positive_override_ratio': parse_float(shield.get('shield_true_positive_override_ratio_mean')),
            'false_positive_override_ratio': parse_float(shield.get('shield_false_positive_override_ratio_mean')),
            'selected_precision': parse_float(shield.get('shield_selected_action_risk_precision_mean')),
            'selected_recall': parse_float(shield.get('shield_selected_action_risk_recall_mean')),
            'selected_fpr': parse_float(shield.get('shield_selected_action_risk_fpr_mean')),
            'selected_risk_rate': parse_float(shield.get('shield_selected_action_risk_rate_mean')),
            'base_fail_reasons': base_fail,
            'shield_fail_reasons': shield_fail,
            'fail_reason_delta_shield_minus_base': fail_delta,
        })
    return rows


def write_counterfactual_csv(rows):
    fields = [
        'setting',
        'topology',
        'paired_runs',
        'base_success_rate',
        'shield_success_rate',
        'delta_success_rate',
        'delta_ci95_low',
        'delta_ci95_high',
        'positive_seed_pairs',
        'negative_seed_pairs',
        'zero_seed_pairs',
        'effect_label',
        'shield_override_ratio',
        'true_positive_override_ratio',
        'false_positive_override_ratio',
        'selected_precision',
        'selected_recall',
        'selected_fpr',
        'selected_risk_rate',
        'base_fail_reasons',
        'shield_fail_reasons',
        'fail_reason_delta_shield_minus_base',
    ]
    MAINT.mkdir(parents=True, exist_ok=True)
    with COUNTERFACTUAL_CSV_OUT.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key in ['base_fail_reasons', 'shield_fail_reasons', 'fail_reason_delta_shield_minus_base']:
                out[key] = json.dumps(out[key], sort_keys=True)
            writer.writerow(out)


def load_nearmiss_cases():
    cases = []
    seen = set()
    for path in CASE_JSONS:
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        for case in payload.get('cases', []):
            key = (
                case.get('topology'),
                case.get('seed'),
                case.get('task_id'),
                case.get('step_idx'),
                case.get('current_node'),
                case.get('selected_node'),
            )
            if key in seen:
                continue
            seen.add(key)
            candidates = case.get('candidates', [])
            safe_candidates = [
                item for item in candidates
                if item.get('legal') and float(item.get('label', 1.0)) < 0.5
            ]
            risky_candidates = [
                item for item in candidates
                if item.get('legal') and float(item.get('label', 0.0)) >= 0.5
            ]
            selected_idx = int(case.get('action_idx', -1))
            safe_alt = min(safe_candidates, key=lambda item: float(item.get('score', 1.0)), default=None)
            selected = next((item for item in candidates if int(item.get('idx', -2)) == selected_idx), None)
            selected_score = float(case.get('score', 1.0))
            safe_score = float(safe_alt.get('score', 0.0)) if safe_alt else math.nan
            cases.append({
                'case_id': len(cases) + 1,
                'topology': case.get('topology'),
                'seed': int(case.get('seed', 0)),
                'task_id': int(case.get('task_id', 0)),
                'step_idx': int(case.get('step_idx', 0)),
                'current_time': float(case.get('current_time', 0.0)),
                'current_node': int(case.get('current_node', -1)),
                'selected_node': int(case.get('selected_node', -1)),
                'selected_idx': selected_idx,
                'selected_score': selected_score,
                'selected_label': float(selected.get('label', 1.0)) if selected else 1.0,
                'safe_alt_node': int(safe_alt.get('node', -1)) if safe_alt else -1,
                'safe_alt_score': safe_score,
                'safe_alt_margin': selected_score - safe_score if safe_alt else math.nan,
                'legal_safe_count': int(case.get('state', {}).get('legal_safe_count', 0)),
                'legal_risky_count': len(risky_candidates),
                'candidate_count': len(candidates),
                'max_link_util': float(case.get('state', {}).get('max_link_util', 0.0)),
                'max_node_util': float(case.get('state', {}).get('max_node_util', 0.0)),
                'deadline': float(case.get('task', {}).get('deadline', 0.0)),
                'hops_used': int(case.get('task', {}).get('hops_used', 0)),
                'hop_budget': int(case.get('task', {}).get('hop_budget', 0)),
                'task_type': str(case.get('task', {}).get('task_type', '')),
                'candidates': candidates,
            })
    cases.sort(
        key=lambda item: (
            item['legal_safe_count'] <= 0,
            -float(item['safe_alt_margin']) if not math.isnan(float(item['safe_alt_margin'])) else -1.0,
            item['topology'],
            item['task_id'],
        )
    )
    for idx, case in enumerate(cases, start=1):
        case['case_id'] = idx
    return cases


def write_nearmiss_csv(cases):
    fields = [
        'case_id',
        'topology',
        'seed',
        'task_id',
        'step_idx',
        'current_time',
        'current_node',
        'selected_node',
        'selected_idx',
        'selected_score',
        'selected_label',
        'safe_alt_node',
        'safe_alt_score',
        'safe_alt_margin',
        'legal_safe_count',
        'legal_risky_count',
        'candidate_count',
        'max_link_util',
        'max_node_util',
        'deadline',
        'hops_used',
        'hop_budget',
        'task_type',
        'candidates',
    ]
    MAINT.mkdir(parents=True, exist_ok=True)
    with NEARMISS_CSV_OUT.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in cases:
            out = dict(row)
            out['candidates'] = json.dumps(row['candidates'], sort_keys=True)
            writer.writerow(out)


def plot_distribution(rows):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    bins = [0.0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 0.95, 1.000001]
    labels = ['<.001', '.001-.01', '.01-.05', '.05-.10', '.10-.20', '.20-.50', '.50-.80', '.80-.95', '>=.95']
    safe_counts = np.zeros(len(labels), dtype=float)
    risky_counts = np.zeros(len(labels), dtype=float)
    for row in rows:
        score = min(max(row['score'], 0.0), 1.0)
        idx = np.searchsorted(bins, score, side='right') - 1
        idx = min(max(idx, 0), len(labels) - 1)
        if row['label'] >= 0.5:
            risky_counts[idx] += 1.0
        else:
            safe_counts[idx] += 1.0

    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    x = np.arange(len(labels))
    ax.bar(x, safe_counts, color='#4C78A8', label='True safe selected action')
    ax.bar(x, risky_counts, bottom=safe_counts, color='#E45756', label='True risky selected action')
    ax.set_yscale('log')
    ax.set_ylabel('Selected-action count (log)')
    ax.set_xlabel('Predicted selected-action risk score')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha='right')
    ax.axvline(7.5, color='#333333', linewidth=1.0, linestyle='--')
    ax.text(7.6, max(safe_counts + risky_counts) * 0.35, 'threshold=0.95', fontsize=8)
    ax.legend(frameon=False, fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIST, dpi=300)
    plt.close(fig)


def plot_counterfactual(rows):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    names = [row['topology'].replace('_MEC_300', '') for row in rows]
    base = [pct(row['base_success_rate']) for row in rows]
    shield = [pct(row['shield_success_rate']) for row in rows]
    delta = [pct(row['delta_success_rate']) for row in rows]
    override = [pct(row['shield_override_ratio']) for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={'width_ratios': [1.25, 1.0]})
    x = np.arange(len(names))
    width = 0.34
    axes[0].bar(x - width / 2, base, width=width, label='No shield', color='#9E9E9E')
    axes[0].bar(x + width / 2, shield, width=width, label='Risk shield', color='#4C78A8')
    for i, value in enumerate(delta):
        axes[0].text(i, max(base[i], shield[i]) + 1.5, f'+{value:.2f} pp', ha='center', fontsize=8)
    axes[0].set_ylabel('Success rate (%)')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylim(0, max(max(base), max(shield)) + 10)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)

    axes[1].bar(x, override, color='#F58518', width=0.48)
    for i, value in enumerate(override):
        axes[1].text(i, value + 1.0, f'{value:.1f}%', ha='center', fontsize=8)
    axes[1].set_ylabel('Shield override/query (%)')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_ylim(0, max(override) + 12)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_COUNTERFACTUAL, dpi=300)
    plt.close(fig)


def plot_nearmiss_cases(cases):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    selected_cases = [case for case in cases if case['legal_safe_count'] > 0]
    if not selected_cases:
        selected_cases = cases
    selected_cases = selected_cases[: min(3, len(selected_cases))]
    if not selected_cases:
        return

    case_labels = [f'C{i + 1}' for i, _case in enumerate(selected_cases)]
    max_candidates = max(
        len([item for item in case['candidates'] if item.get('legal')])
        for case in selected_cases
    )
    score_matrix = np.full((len(selected_cases), max_candidates), np.nan, dtype=float)
    selected_pos = []
    safe_pos = []
    for row_idx, case in enumerate(selected_cases):
        legal_candidates = [
            item for item in case['candidates']
            if item.get('legal')
        ]
        legal_candidates.sort(key=lambda item: float(item.get('score', 0.0)), reverse=True)
        selected_col = None
        safe_col = None
        for col_idx, item in enumerate(legal_candidates):
            score_matrix[row_idx, col_idx] = float(item.get('score', 0.0))
            if int(item.get('idx', -1)) == int(case['selected_idx']):
                selected_col = col_idx
            if int(item.get('node', -2)) == int(case['safe_alt_node']):
                safe_col = col_idx
        selected_pos.append(selected_col)
        safe_pos.append(safe_col)

    context_cols = ['Risky\nshare', 'Risk\ngap', 'Link\nutil.', 'Node\nutil.']
    context = []
    for case in selected_cases:
        candidate_count = max(1, int(case['candidate_count']))
        gap = (
            float(case['safe_alt_margin'])
            if not math.isnan(float(case['safe_alt_margin']))
            else 0.0
        )
        context.append([
            float(case['legal_risky_count']) / candidate_count,
            max(0.0, min(1.0, gap)),
            max(0.0, min(1.0, float(case['max_link_util']))),
            max(0.0, min(1.0, float(case['max_node_util']))),
        ])
    context = np.asarray(context, dtype=float)

    with plt.rc_context({
        'font.size': 8,
        'axes.labelsize': 8,
        'axes.titlesize': 9,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    }):
        fig = plt.figure(figsize=(7.2, 4.35))
        grid = fig.add_gridspec(
            2,
            2,
            width_ratios=[1.45, 0.90],
            height_ratios=[1.0, 1.0],
            hspace=0.62,
            wspace=0.52,
        )
        ax_rank = fig.add_subplot(grid[0, 0])
        ax_gap = fig.add_subplot(grid[1, 0])
        ax_context = fig.add_subplot(grid[:, 1])

        cmap = LinearSegmentedColormap.from_list(
            'near_miss_risk',
            ['#14866D', '#F2C94C', '#C93C3C'],
        )
        cmap.set_bad(color='#F2F2F2')
        image = ax_rank.imshow(
            score_matrix,
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            aspect='auto',
        )
        ax_rank.set_title('(a) Candidate risk landscape', loc='left', fontweight='bold')
        ax_rank.set_xlabel('Candidate rank (high risk to low risk)')
        ax_rank.set_ylabel('Near-miss case')
        ax_rank.set_yticks(np.arange(len(selected_cases)))
        ax_rank.set_yticklabels(case_labels)
        ax_rank.set_xticks(np.arange(max_candidates))
        ax_rank.set_xticklabels([str(idx + 1) for idx in range(max_candidates)])
        ax_rank.tick_params(length=0)
        for row_idx in range(score_matrix.shape[0]):
            for col_idx in range(score_matrix.shape[1]):
                if math.isnan(float(score_matrix[row_idx, col_idx])):
                    continue
                value = score_matrix[row_idx, col_idx]
                text_color = 'white' if value >= 0.72 else '#202020'
                ax_rank.text(col_idx, row_idx, f'{value:.2f}', ha='center', va='center', fontsize=6, color=text_color)
        for row_idx, col_idx in enumerate(selected_pos):
            if col_idx is None:
                continue
            ax_rank.add_patch(Rectangle((col_idx - 0.48, row_idx - 0.48), 0.96, 0.96, fill=False, lw=1.8, ec='#111111'))
            ax_rank.text(col_idx, row_idx - 0.34, r'$\pi$', ha='center', va='center', fontsize=8, color='#111111')
        for row_idx, col_idx in enumerate(safe_pos):
            if col_idx is None:
                continue
            ax_rank.add_patch(Rectangle((col_idx - 0.43, row_idx - 0.43), 0.86, 0.86, fill=False, lw=1.6, ec='#006D5B'))
            ax_rank.text(col_idx, row_idx + 0.34, r'$\checkmark$', ha='center', va='center', fontsize=8, color='#006D5B')
        for spine in ax_rank.spines.values():
            spine.set_visible(False)
        cbar = fig.colorbar(
            image,
            ax=ax_rank,
            orientation='horizontal',
            fraction=0.12,
            pad=0.22,
            aspect=35,
        )
        cbar.set_label('Predicted risk score', labelpad=1)
        cbar.outline.set_visible(False)

        y = np.arange(len(selected_cases))
        selected_scores = [float(case['selected_score']) for case in selected_cases]
        safe_scores = [
            0.0 if math.isnan(float(case['safe_alt_score'])) else float(case['safe_alt_score'])
            for case in selected_cases
        ]
        for idx, (safe_score, selected_score) in enumerate(zip(safe_scores, selected_scores)):
            ax_gap.plot([safe_score, selected_score], [idx, idx], color='#B8B8B8', lw=2.2, zorder=1)
            ax_gap.scatter(safe_score, idx, s=45, color='#14866D', edgecolor='white', linewidth=0.7, zorder=3)
            ax_gap.scatter(selected_score, idx, s=52, color='#C93C3C', edgecolor='#111111', linewidth=0.7, zorder=4)
            ax_gap.text(
                min(1.02, selected_score + 0.035),
                idx,
                f'+{selected_score - safe_score:.2f}',
                va='center',
                fontsize=7,
                color='#404040',
            )
        ax_gap.axvline(THRESHOLD, color='#555555', lw=0.9, ls='--')
        ax_gap.text(
            THRESHOLD - 0.01,
            0.96,
            r'$\delta=0.95$',
            transform=ax_gap.get_xaxis_transform(),
            ha='right',
            va='top',
            fontsize=7,
            color='#555555',
        )
        ax_gap.set_xlim(-0.02, 1.08)
        ax_gap.set_ylim(-0.55, len(selected_cases) - 0.45)
        ax_gap.set_yticks(y)
        ax_gap.set_yticklabels(case_labels)
        ax_gap.invert_yaxis()
        ax_gap.set_xlabel('Risk score')
        ax_gap.set_title('(b) Policy action vs. safest legal alternative', loc='left', fontweight='bold')
        ax_gap.scatter([], [], s=45, color='#14866D', label='Safest legal alternative')
        ax_gap.scatter([], [], s=52, color='#C93C3C', edgecolor='#111111', label='Policy-selected action')
        ax_gap.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.0, -0.25), ncol=1, borderaxespad=0.0)
        ax_gap.spines['top'].set_visible(False)
        ax_gap.spines['right'].set_visible(False)

        context_image = ax_context.imshow(
            context,
            cmap='Blues',
            vmin=0.0,
            vmax=1.0,
            aspect='auto',
        )
        ax_context.set_title('(c) Local pressure context', loc='left', fontweight='bold')
        ax_context.set_xticks(np.arange(len(context_cols)))
        ax_context.set_xticklabels(context_cols)
        ax_context.set_yticks(np.arange(len(selected_cases)))
        ax_context.set_yticklabels(case_labels)
        ax_context.tick_params(length=0)
        for row_idx in range(context.shape[0]):
            for col_idx in range(context.shape[1]):
                value = context[row_idx, col_idx]
                color = 'white' if value > 0.56 else '#203040'
                ax_context.text(col_idx, row_idx, f'{value:.2f}', ha='center', va='center', fontsize=7, color=color)
        for spine in ax_context.spines.values():
            spine.set_visible(False)

        fig.subplots_adjust(left=0.10, right=0.98, top=0.93, bottom=0.16)
        fig.savefig(FIG_NEARMISS, dpi=450)
        fig.savefig(FIG_NEARMISS_PDF)
    plt.close(fig)


def write_json(raw_summary, counterfactual_rows, nearmiss_cases):
    payload = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'sources': {
            'raw_score_csv': rel(RAW_SCORE_CSV),
            'counterfactual_specs': [
                {
                    'setting': spec['setting'],
                    'paired_stats': rel(spec['paired_stats']),
                    'shield_eval': rel(spec['shield_eval']),
                }
                for spec in COUNTERFACTUAL_SPECS
            ],
            'case_jsons': [rel(path) for path in CASE_JSONS if path.exists()],
        },
        'threshold': THRESHOLD,
        'selected_action_risk_distribution': raw_summary,
        'shield_override_counterfactual': counterfactual_rows,
        'near_miss_cases': nearmiss_cases,
        'figures': {
            'selected_action_distribution': rel(FIG_DIST),
            'override_counterfactual': rel(FIG_COUNTERFACTUAL),
            'near_miss_cases': rel(FIG_NEARMISS),
            'near_miss_cases_pdf': rel(FIG_NEARMISS_PDF),
        },
    }
    MAINT.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')


def write_markdown(raw_summary, counterfactual_rows, nearmiss_cases):
    lines = [
        '# Risk Shield Mechanism Evidence',
        '',
        f'Generated: {datetime.now(timezone.utc).isoformat()}',
        '',
        '## Scope',
        '',
        'This note packages three diagnostic artifacts for the learned risk shield:',
        '',
        '- selected-action risk-score distribution;',
        '- same-seed no-shield vs shield counterfactual comparison plus override-level risk labels;',
        '- near-miss selected-risk samples with candidate-level visualization.',
        '',
        'The selected-action threshold used in the summaries is `0.95`.',
        '',
        '## Selected-Action Risk Score Distribution',
        '',
        f'![Selected-action risk distribution](figures/{FIG_DIST.name})',
        '',
        '| Topology | Samples | True risk | Pred. risk >=0.95 | Precision | Recall | FPR | Median | P95 | P99 | Invalid action |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in raw_summary:
        lines.append(
            '| {topology} | {samples} | {risk} | {pred} | {precision} | {recall} | {fpr} | {median:.4f} | {p95:.4f} | {p99:.4f} | {invalid} |'.format(
                topology=row['topology'],
                samples=row['samples'],
                risk=fmt_pct(row['true_risk_rate']),
                pred=fmt_pct(row['predicted_risk_rate_at_095']),
                precision=fmt_pct(row['precision_at_095']),
                recall=fmt_pct(row['recall_at_095']),
                fpr=fmt_pct(row['fpr_at_095']),
                median=row['score_median'],
                p95=row['score_p95'],
                p99=row['score_p99'],
                invalid=fmt_pct(row['invalid_action_rate']),
            )
        )

    lines.extend([
        '',
        '## Shield Override Counterfactual',
        '',
        f'![Shield override counterfactual](figures/{FIG_COUNTERFACTUAL.name})',
        '',
        '| Setting | Base SR | Shield SR | Delta | CI95 | Seed pairs +/-/0 | Override | TP override | FP override | Selected recall | Selected FPR | Failure delta, shield-base |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ])
    for row in counterfactual_rows:
        seed_pairs = f"{row['positive_seed_pairs']}/{row['negative_seed_pairs']}/{row['zero_seed_pairs']}"
        ci = f"[{fmt_pp(row['delta_ci95_low'])}, {fmt_pp(row['delta_ci95_high'])}]"
        fail_delta = ', '.join(
            f"{key}: {value:+d}"
            for key, value in sorted(row['fail_reason_delta_shield_minus_base'].items())
        )
        lines.append(
            '| {setting} | {base} | {shield} | {delta} | {ci} | {pairs} | {override} | {tp} | {fp} | {recall} | {fpr} | `{fail}` |'.format(
                setting=row['setting'],
                base=fmt_pct(row['base_success_rate']),
                shield=fmt_pct(row['shield_success_rate']),
                delta=fmt_pp(row['delta_success_rate']),
                ci=ci,
                pairs=seed_pairs,
                override=fmt_pct(row['shield_override_ratio']),
                tp=fmt_pct(row['true_positive_override_ratio']),
                fp=fmt_pct(row['false_positive_override_ratio']),
                recall=fmt_pct(row['selected_recall']),
                fpr=fmt_pct(row['selected_fpr']),
                fail=fail_delta,
            )
        )

    lines.extend([
        '',
        '## Near-Miss Mining Samples',
        '',
        f'![Near-miss selected-risk cases](figures/{FIG_NEARMISS.name})',
        '',
        '| Case | Topology | Seed | Task/Step | Selected node | Selected risk | Safe alt | Safe risk | Legal safe/risky | Max link util | Max node util |',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for case in nearmiss_cases[:8]:
        safe_risk = '-' if math.isnan(float(case['safe_alt_score'])) else f"{case['safe_alt_score']:.4f}"
        lines.append(
            '| {case_id} | {topology} | {seed} | {task}/{step} | {selected_node} | {selected_score:.4f} | {safe_alt_node} | {safe_risk} | {safe}/{risky} | {mlu:.3f} | {nlu:.3f} |'.format(
                case_id=case['case_id'],
                topology=case['topology'],
                seed=case['seed'],
                task=case['task_id'],
                step=case['step_idx'],
                selected_node=case['selected_node'],
                selected_score=case['selected_score'],
                safe_alt_node=case['safe_alt_node'],
                safe_risk=safe_risk,
                safe=case['legal_safe_count'],
                risky=case['legal_risky_count'],
                mlu=case['max_link_util'],
                nlu=case['max_node_util'],
            )
        )

    lines.extend([
        '',
        '## Interpretation',
        '',
        '- The selected-action score distribution is strongly bimodal: most safe selected actions stay near zero, while mined selected-risk failures often score near one.',
        '- Under hard pressure, same-seed shield counterfactuals are positive but not huge: +1.16 pp on BA and +3.20 pp on Waxman. This supports the shield as a safety layer, not as a replacement for admission control.',
        '- Override-level labels are mostly true positives in hard pressure runs, but the failure-delta table shows mode shifting. Waxman reduces max-hop failures while increasing deadline/no-legal failures, so the paper should report failure composition rather than only success rate.',
        '- Near-miss samples show the actionable training signal: the policy can select a high-risk legal action even when a low-risk legal alternative exists. These cases are the right material for active mining, tail weighting, or policy-conditioned shield training.',
        '',
        '## Outputs',
        '',
        f'- `{rel(DIST_CSV_OUT)}`',
        f'- `{rel(COUNTERFACTUAL_CSV_OUT)}`',
        f'- `{rel(NEARMISS_CSV_OUT)}`',
        f'- `{rel(JSON_OUT)}`',
    ])

    DOCS.mkdir(parents=True, exist_ok=True)
    MD_OUT.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    raw_rows = load_raw_scores()
    raw_summary = summarize_raw_scores(raw_rows)
    counterfactual_rows = load_counterfactual_rows()
    nearmiss_cases = load_nearmiss_cases()

    write_distribution_csv(raw_summary)
    write_counterfactual_csv(counterfactual_rows)
    write_nearmiss_csv(nearmiss_cases)

    plot_distribution(raw_rows)
    plot_counterfactual(counterfactual_rows)
    plot_nearmiss_cases(nearmiss_cases)

    write_json(raw_summary, counterfactual_rows, nearmiss_cases)
    write_markdown(raw_summary, counterfactual_rows, nearmiss_cases)

    print(f'Wrote {DIST_CSV_OUT}')
    print(f'Wrote {COUNTERFACTUAL_CSV_OUT}')
    print(f'Wrote {NEARMISS_CSV_OUT}')
    print(f'Wrote {JSON_OUT}')
    print(f'Wrote {MD_OUT}')
    print(f'Wrote {FIG_DIST}')
    print(f'Wrote {FIG_COUNTERFACTUAL}')
    print(f'Wrote {FIG_NEARMISS}')
    print(f'Wrote {FIG_NEARMISS_PDF}')


if __name__ == '__main__':
    main()
