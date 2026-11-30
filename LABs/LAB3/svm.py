"""手写核矩阵 + sklearn SVC(precomputed)（学生版：需要补全）。"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC


def rbf_kernel(X1, X2, gamma):
    """【需要补全】返回 RBF 核矩阵 K[i,j] = exp(-gamma * ||x_i - x_j||^2)。
    提示：||a-b||^2 = ||a||^2 + ||b||^2 - 2*a·b，
    用矩阵乘法一次算出全部成对距离（形状 n1 x n2），不要写双重 for 循环。
    """
    raise NotImplementedError('请实现 RBF 核矩阵')


def poly_kernel(X1, X2, degree=3, coef0=1.0, gamma=1.0):
    """【需要补全】返回多项式核矩阵 K[i,j] = (gamma * x_i·x_j + coef0) ** degree。"""
    raise NotImplementedError('请实现多项式核矩阵')


class KernelSVM(BaseEstimator, ClassifierMixin):
    """核函数由你实现，优化问题交给 SVC(kernel='precomputed')。"""

    def __init__(self, kernel='rbf', C=1.0, gamma='scale', degree=3, coef0=1.0, random_state=42):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.random_state = random_state

    def _kernel(self, X1, X2):
        """【需要补全】按 self.kernel 分发，返回核矩阵：
        - 'linear': 内积矩阵 X1 @ X2.T
        - 'rbf'  : rbf_kernel(X1, X2, self.gamma_)
        - 'poly' : poly_kernel(X1, X2, self.degree, self.coef0, self.gamma_)
        其他取值抛 ValueError。
        """
        raise NotImplementedError('请在 _kernel 中分发到三种核')

    def fit(self, X, y):
        """【需要补全】
        1) 解析 gamma：'scale' -> 1/(n_features * 总体方差)，'auto' -> 1/n_features，
           数值则直接取用；结果保存到 self.gamma_；
        2) 保存 self.X_train_；
        3) 用 self._kernel(X, X) 构造训练核矩阵；
        4) 调用 SVC(kernel='precomputed', C=self.C, probability=True,
           random_state=self.random_state) 求解并保存 self.model_；
        5) 设置 self.classes_。
        """
        raise NotImplementedError('请实现 fit')

    def predict(self, X):
        """【需要补全】计算 self._kernel(X, self.X_train_) 后交给 self.model_ 预测。"""
        raise NotImplementedError('请实现 predict')

    def predict_proba(self, X):
        """【需要补全】同上，返回 self.model_.predict_proba 的概率。"""
        raise NotImplementedError('请实现 predict_proba')


def get_model(method, args, random_state=42):
    """给定工厂函数：method=linear/rbf/poly；args 是配置 dict 或 Namespace。"""
    if method not in ('linear', 'rbf', 'poly'):
        raise ValueError(f'unknown SVM kernel: {method}')
    d = args if isinstance(args, dict) else vars(args)
    return KernelSVM(kernel=method, C=float(d.get('C', 1)), gamma=d.get('gamma', 'scale'),
                     degree=int(d.get('degree', 3)), coef0=float(d.get('coef0', 1.0)),
                     random_state=random_state)
