"""ID3/CART 风格的连续特征信息增益树（学生版：需要补全）。

节点约定（嵌套 dict）：
- 内部节点: {'is_leaf': False, 'feature': int, 'threshold': float,
             'proba': [p0, p1, p2], 'left': 节点, 'right': 节点}
- 叶子节点: {'is_leaf': True, 'proba': [p0, p1, p2]}
proba 为该节点样本的三分类（加权）类别分布；样本划分规则为
X[ids, feature] <= threshold 走 left，否则走 right。
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def compute_entropy(y, sample_weight=None):
    """【需要补全】信息熵 H(y) = -sum_k p_k * log2(p_k)。
    sample_weight 可选：AdaBoost 会传入样本权重，此时 p 用加权和计算。
    """
    raise NotImplementedError('请实现熵')


def split_dataset(X, node_indices, feature, threshold=None):
    """【需要补全】按 X[ids, feature] <= threshold 把 node_indices 分成
    (left_ids, right_ids) 两个列表；threshold 缺省时取本节点该特征的中位数。
    """
    raise NotImplementedError('请实现数据切分')


def compute_information_gain(X, y, node_indices, feature, threshold=None, sample_weight=None):
    """【需要补全】给定 feature 与 threshold 的信息增益：
    Gain = H(当前节点) - (wl/whole) * H(left) - (wr/whole) * H(right)，
    其中 wl/wr 为左右子集的样本权重和（无权重时记 1）。
    样本不足、子集为空或权重和为 0 时返回 0。
    """
    raise NotImplementedError('请实现信息增益')


def _candidate_thresholds(values, max_thresholds):
    """给定辅助函数：在特征取值中挑出至多 max_thresholds 个候选阈值。"""
    unique = np.unique(values)
    if len(unique) < 2:
        return np.empty(0)
    if len(unique) <= max_thresholds + 1:
        return (unique[:-1] + unique[1:]) / 2.0
    return np.unique(np.quantile(values, np.linspace(0, 1, max_thresholds + 2)[1:-1]))


def get_best_split(X, y, node_indices, sample_weight=None, max_thresholds=10):
    """【需要补全】遍历每个特征的候选阈值（_candidate_thresholds），
    返回增益最大的 (feature, threshold, information_gain)；
    无可分裂时返回 (None, None, 0.0)。
    """
    raise NotImplementedError('请实现最佳切分搜索')


def build_tree_recursive(X, y, node_indices, branch_name, max_depth, current_depth,
                         sample_weight=None, min_samples_split=2, max_thresholds=10):
    """【需要补全】递归建树，返回符合文件头节点约定的 dict。
    - 叶子保存三分类加权类别分布 proba；
    - 停止条件：current_depth >= max_depth、样本数 < min_samples_split、
      无有效分裂（feature is None 或增益≈0）、或节点已纯（只有一类）；
    - 内部节点必须递归生成 left/right 两个子树。
    """
    raise NotImplementedError('请实现递归建树')


class DecisionTreeModel(BaseEstimator, ClassifierMixin):
    def __init__(self, max_depth=7, min_samples_split=12, max_thresholds=10):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_thresholds = max_thresholds

    def fit(self, X, y, sample_weight=None):
        """【需要补全】
        1) 校验 y 只含 0/1/2，设置 self.classes_ 与 self.n_features_in_；
        2) 以全部样本索引、branch_name='root' 调用 build_tree_recursive；
        3) 把结果保存到 self.tree_。
        """
        raise NotImplementedError('请实现 fit')

    def predict_proba(self, X):
        """【需要补全】每个样本从 self.tree_ 根节点出发，按 feature/threshold
        走到叶子，返回叶子 proba，形状 (n, 3)。"""
        raise NotImplementedError('请实现 predict_proba')

    def predict(self, X):
        """【需要补全】对 predict_proba 逐行取 argmax，返回类别。"""
        raise NotImplementedError('请实现 predict')


def get_model(args):
    """给定工厂函数：按配置 dict 创建 DecisionTreeModel。"""
    return DecisionTreeModel(max_depth=int(args.get('max_depth', 7)),
                             min_samples_split=int(args.get('min_samples_split', 12)),
                             max_thresholds=int(args.get('max_thresholds', 10)))
