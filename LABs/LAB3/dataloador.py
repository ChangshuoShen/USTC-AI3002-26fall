"""数据加载与预处理模块（学生版：需要补全 FeaturePreprocessor）。"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

LABELS = (0, 1, 2)


def load(data_dir, split='train'):
    """读取 (X: 原始 DataFrame, y: ndarray, ids)；sample_id 只用于对齐，不进入模型。"""
    if split not in {'train', 'validation'}:
        raise ValueError('学生版只支持 train 与 validation')
    df = pd.read_csv(Path(data_dir) / f'{split}.csv')
    if not {'sample_id', 'label'}.issubset(df):
        raise ValueError('缺少 sample_id 或 label')
    return df.drop(columns=['sample_id', 'label']), df['label'].to_numpy(dtype=int), df['sample_id'].to_numpy()


class FeaturePreprocessor(BaseEstimator, TransformerMixin):
    """训练时学习统计量，验证/预测时应用同一套统计量，避免数据泄漏。"""

    def __init__(self, scale_numeric=True, use_onehot=True):
        self.scale_numeric = scale_numeric
        self.use_onehot = use_onehot

    def fit(self, X, y=None):
        """【需要补全】只在训练集上学习并保存以下属性：
        - columns_:   列名与列顺序（transform 按它对齐输入）
        - numeric_:   数值列名列表
        - means_/stds_: 数值列均值/标准差（标准差为 0 时记 1，避免除零）
        - categorical_: 类别列名列表
        - categories_: 每个类别列在训练集中出现过的取值表（缺失值也要有固定约定）
        注意：均值、标准差、取值表都只能来自训练集，验证集不得参与。
        """
        raise NotImplementedError('请在 fit 中完成统计量学习')

    def transform(self, X):
        """【需要补全】把原始 DataFrame 转成二维 float 数组：
        1) 用 _frame 去掉 sample_id/label 并按 columns_ 对齐，缺列时报错；
        2) 数值列：缺失值用训练集均值填充，scale_numeric=True 时再标准化；
        3) 类别列：use_onehot=True 时按 categories_ 做 one-hot；
           use_onehot=False 时按取值表编码成整数（未见取值给 -1）；
        4) 各部分按列拼接，返回与 fit 时维度一致的二维数组。
        """
        raise NotImplementedError('请在 transform 中完成特征转换')

    @staticmethod
    def _frame(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError('请传入原始列的 pandas.DataFrame')
        return X.drop(columns=['sample_id', 'label'], errors='ignore')


def preprocess(X_train, X_eval, config):
    """便捷接口：先在训练集拟合再转换验证集。主流程请用 Pipeline 管理 preprocessor。"""
    pre = FeaturePreprocessor(**config)
    return pre.fit_transform(X_train), pre.transform(X_eval), pre
