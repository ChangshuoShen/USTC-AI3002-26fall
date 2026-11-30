"""实验配置入口。可直接修改 DEFAULT_CONFIG 或使用 --config JSON 和命令行参数。"""
import argparse
import copy
import json
from pathlib import Path

DEFAULT_CONFIG = {
    'data_dir': '2025dai',
    'output_dir': 'outputs',
    'seed': 42,
    'model': 'voting',  # svm / decision_tree / voting / bagging / adaboost
    'preprocessing': {'scale_numeric': True, 'use_onehot': True},
    'svm': {'kernel': 'linear', 'C': 0.1, 'gamma': 'scale', 'degree': 3, 'coef0': 1.0},
    'decision_tree': {'max_depth': 7, 'min_samples_split': 12, 'max_thresholds': 10},
    'ensemble': {
        'method': 'bagging', 'n_estimators': 15, 'learning_rate': 0.6,
        'base_max_depth': 5, 'voting_models': ['svm', 'decision_tree', 'bagging']
    }
}


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description='LAB3 实验训练配置')
    p.add_argument('--config', default=None, help='可选 JSON 配置文件')
    p.add_argument('--data-dir', default=None)
    p.add_argument('--output-dir', default=None)
    p.add_argument('--model', choices=['svm','decision_tree','voting','bagging','adaboost'], default=None)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--svm-kernel', choices=['linear','rbf','poly'], default=None)
    p.add_argument('--svm-C', type=float, default=None)
    p.add_argument('--svm-gamma', default=None)
    p.add_argument('--svm-degree', type=int, default=None)
    p.add_argument('--tree-max-depth', type=int, default=None)
    p.add_argument('--tree-min-samples-split', type=int, default=None)
    p.add_argument('--tree-max-thresholds', type=int, default=None)
    p.add_argument('--base-max-depth', type=int, default=None)
    p.add_argument('--voting-models', nargs='+', choices=['svm', 'decision_tree', 'bagging', 'adaboost'], default=None)
    p.add_argument('--n-estimators', type=int, default=None)
    p.add_argument('--learning-rate', type=float, default=None)
    p.add_argument('--final', action='store_true', help='合并 train+validation 重训，并对 hidden_test_features.csv 生成预测')
    args = p.parse_args(argv)
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.config:
        with open(args.config, encoding='utf-8') as f:
            overrides = json.load(f)
        _deep_update(cfg, overrides)
    for attr, key in [('data_dir','data_dir'),('output_dir','output_dir'),('model','model'),('seed','seed')]:
        value = getattr(args, attr)
        if value is not None: cfg[key] = value
    for attr, key in [('svm_kernel','kernel'),('svm_C','C'),('svm_gamma','gamma'),('svm_degree','degree')]:
        value = getattr(args, attr)
        if value is not None: cfg['svm'][key] = value
    if args.tree_max_depth is not None: cfg['decision_tree']['max_depth'] = args.tree_max_depth
    if args.tree_min_samples_split is not None: cfg['decision_tree']['min_samples_split'] = args.tree_min_samples_split
    if args.tree_max_thresholds is not None: cfg['decision_tree']['max_thresholds'] = args.tree_max_thresholds
    if args.base_max_depth is not None: cfg['ensemble']['base_max_depth'] = args.base_max_depth
    if args.voting_models is not None: cfg['ensemble']['voting_models'] = args.voting_models
    if args.n_estimators is not None: cfg['ensemble']['n_estimators'] = args.n_estimators
    if args.learning_rate is not None: cfg['ensemble']['learning_rate'] = args.learning_rate
    if cfg['model'] in ('voting','bagging','adaboost'):
        cfg['ensemble']['method'] = cfg['model']
    cfg['final'] = args.final
    return cfg


def _deep_update(dst, src):
    for k,v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k),dict): _deep_update(dst[k],v)
        else: dst[k]=v
