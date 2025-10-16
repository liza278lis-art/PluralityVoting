
import argparse
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Optional, Iterable, Dict, Any
import pandas as pd
import random
import os

@dataclass
class Config:
    db_path: str
    sql_query: str
    id_col: str
    value_col: str
    truth_col: Optional[str]
    versions: Optional[Iterable[str]]
    tie_policy: str  # 'reject' | 'lexi' | 'first' | 'random'
    normalize: str   # 'none' | 'lower' | 'number'
    out_dir: str
    dump_votes: bool

def normalize_value(x: Any, mode: str):
    if x is None:
        return None
    if mode == 'none':
        return x
    if mode == 'lower':
        return str(x).strip().lower()
    if mode == 'number':
        try:
            as_float = float(str(x).strip())
            if as_float.is_integer():
                return int(as_float)
            return as_float
        except Exception:
            return x
    raise ValueError(f"Unknown normalize mode: {mode}")

def plurality_vote(values: Iterable[Any], tie_policy: str):
    cnt = Counter(values)
    if not cnt:
        return None, cnt
    max_freq = max(cnt.values())
    leaders = [v for v, c in cnt.items() if c == max_freq]

    if len(leaders) == 1:
        return leaders[0], cnt

    if tie_policy == 'reject':
        return None, cnt
    elif tie_policy == 'lexi':
        leaders_sorted = sorted([str(v) for v in leaders])
        return leaders_sorted[0], cnt
    elif tie_policy == 'first':
        return leaders[0], cnt
    elif tie_policy == 'random':
        return random.choice(leaders), cnt
    else:
        raise ValueError(f"Unknown tie policy: {tie_policy}")

def load_dataframe(cfg: Config) -> pd.DataFrame:
    with sqlite3.connect(cfg.db_path) as con:
        df = pd.read_sql_query(cfg.sql_query, con)
    required = {cfg.id_col, cfg.value_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"В выборке отсутствуют обязательные столбцы: {missing}. Есть столбцы: {list(df.columns)}")
    if cfg.versions is not None and 'version_id' in df.columns:
        df = df[df['version_id'].astype(str).isin({str(v) for v in cfg.versions})]
    return df

def run(cfg: Config):
    os.makedirs(cfg.out_dir, exist_ok=True)
    df = load_dataframe(cfg)

    df['_norm_value'] = df[cfg.value_col].map(lambda x: normalize_value(x, cfg.normalize))

    winners = []
    votes_dump_rows = []

    grouped = df.groupby(cfg.id_col, sort=False)
    for exp_id, g in grouped:
        vals = list(g['_norm_value'].dropna())
        winner, cnt = plurality_vote(vals, cfg.tie_policy)
        winners.append({
            cfg.id_col: exp_id,
            'winner': winner,
            'total_votes': int(sum(cnt.values())),
            'unique_values': int(len(cnt)),
            'is_tie': int(winner is None and len(cnt) > 0)
        })
        if cfg.dump_votes:
            for val, c in cnt.items():
                votes_dump_rows.append({cfg.id_col: exp_id, 'value': val, 'count': int(c)})

    winners_df = pd.DataFrame(winners)
    winners_path = os.path.join(cfg.out_dir, 'winners.csv')
    winners_df.to_csv(winners_path, index=False)

    metrics_report = []
    if cfg.truth_col and cfg.truth_col in df.columns:
        truth_map: Dict[Any, Any] = {}
        for exp_id, g in grouped:
            truths = [t for t in g[cfg.truth_col].tolist() if pd.notna(t)]
            truth_map[exp_id] = truths[0] if truths else None

        winners_df['ground_truth'] = winners_df[cfg.id_col].map(truth_map)
        winners_df['_norm_truth'] = winners_df['ground_truth'].map(lambda x: normalize_value(x, cfg.normalize))
        winners_df['correct'] = (winners_df['winner'] == winners_df['_norm_truth']).astype(int)

        total = len(winners_df)
        known_truth = int(winners_df['_norm_truth'].notna().sum())
        abstain = int(winners_df['winner'].isna().sum())
        correct = int(winners_df['correct'].sum())
        accuracy = (correct / known_truth) if known_truth else None

        metrics_report.append(f"Экспериментов всего: {total}")
        metrics_report.append(f"Есть ground truth: {known_truth}")
        metrics_report.append(f"Отказов (ничья/нет голосов): {abstain}")
        if known_truth:
            metrics_report.append(f"Правильных ответов: {correct}")
            metrics_report.append(f"Точность (на известных истинах): {accuracy:.4f}")

        metrics_path = os.path.join(cfg.out_dir, 'metrics.txt')
        with open(metrics_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(metrics_report))

    if cfg.dump_votes and votes_dump_rows:
        dump_df = pd.DataFrame(votes_dump_rows)
        dump_path = os.path.join(cfg.out_dir, 'votes_dump.csv')
        dump_df.to_csv(dump_path, index=False)

    print("Saved:", winners_path)
    if metrics_report:
        print("Saved:", os.path.join(cfg.out_dir, 'metrics.txt'))
    if cfg.dump_votes and votes_dump_rows:
        print("Saved:", os.path.join(cfg.out_dir, 'votes_dump.csv'))

def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Plurality voting over SQLite data")
    p.add_argument('--db', dest='db_path', required=True, help='Путь к SQLite базе')
    p.add_argument('--query', dest='sql_query', required=True, help='SQL-запрос, возвращающий хотя бы id и value')
    p.add_argument('--id-col', dest='id_col', required=True, help='Имя столбца идентификатора эксперимента')
    p.add_argument('--value-col', dest='value_col', required=True, help='Имя столбца с ответом версии')
    p.add_argument('--truth-col', dest='truth_col', default=None, help='(Опц.) имя столбца с истинным значением')
    p.add_argument('--versions', nargs='*', default=None, help='(Опц.) список version_id для фильтрации')
    p.add_argument('--tie-policy', choices=['reject', 'lexi', 'first', 'random'], default='reject')
    p.add_argument('--normalize', choices=['none', 'lower', 'number'], default='none')
    p.add_argument('--out-dir', default='./out')
    p.add_argument('--dump-votes', action='store_true')

    a = p.parse_args()
    return Config(
        db_path=a.db_path,
        sql_query=a.sql_query,
        id_col=a.id_col,
        value_col=a.value_col,
        truth_col=a.truth_col,
        versions=a.versions,
        tie_policy=a.tie_policy,
        normalize=a.normalize,
        out_dir=a.out_dir,
        dump_votes=a.dump_votes,
    )

if __name__ == '__main__':
    cfg = parse_args()
    run(cfg)
