"""公平的三分类指标及混淆矩阵。"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score, confusion_matrix

LABELS = [0, 1, 2]


def evaluate(y_true, y_pred):
    y_true=np.asarray(y_true).reshape(-1)
    y_pred=np.asarray(y_pred).reshape(-1)
    if len(y_true)!=len(y_pred): raise ValueError('预测长度与标签长度不一致')
    if not np.isin(y_pred,LABELS).all(): raise ValueError('预测必须属于 0/1/2')
    cm=confusion_matrix(y_true,y_pred,labels=LABELS)
    critical_count=int(cm[2].sum())
    return {
        'n_samples': int(len(y_true)),
        'accuracy': float(accuracy_score(y_true,y_pred)),
        'macro_f1': float(f1_score(y_true,y_pred,labels=LABELS,average='macro',zero_division=0)),
        'balanced_accuracy': float(recall_score(y_true,y_pred,labels=LABELS,average='macro',zero_division=0)),
        'critical_recall': float(recall_score(y_true,y_pred,labels=[2],average=None,zero_division=0)[0]),
        'critical_as_normal_rate': float(cm[2,0]/critical_count) if critical_count else 0.0,
        'confusion_matrix': cm.tolist(),
    }
