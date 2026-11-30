"""训练→验证→按时间戳保存结果，--final 时合并 train 和 validation 重新训练。"""
import json
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from arguments import parse_arguments
from dataloador import load, FeaturePreprocessor
from evaluator import evaluate
from svm import get_model as get_svm
from tree import get_model as get_tree
from ensemble import get_model as get_ensemble
import random

def create_model(cfg):
    if cfg['model']=='svm':
        clf=get_svm(cfg['svm']['kernel'],cfg['svm'],random_state=cfg['seed'])
    elif cfg['model']=='decision_tree':
        clf=get_tree(cfg['decision_tree'])
    elif cfg['model'] in ('voting','bagging','adaboost'):
        clf=get_ensemble(cfg['model'],cfg['ensemble'],cfg['seed'],
                         svm_args=cfg['svm'],tree_args=cfg['decision_tree'])
    else: raise ValueError(f'unknown model {cfg["model"]}')
    return Pipeline([('preprocess',FeaturePreprocessor(**cfg['preprocessing'])),('classifier',clf)])


def train(cfg):
    cfg['seed'] = int(cfg['seed'])
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    X_train,y_train,_=load(cfg['data_dir'],'train')
    X_val,y_val,_=load(cfg['data_dir'],'validation')
    if list(X_train.columns)!=list(X_val.columns):raise ValueError('train/val feature columns differ')
    print(f'train={len(y_train)}, validation={len(y_val)}, model={cfg["model"]}',flush=True)
    model=create_model(cfg)
    model.fit(X_train,y_train)
    pred=model.predict(X_val)
    result=evaluate(y_val,pred)
    result.update({'model':cfg['model'],'trained_on':'train',
                   'final_model_trained_on':'train+validation' if cfg.get('final') else None,
                   'validation_is_holdout_for_saved_model':not bool(cfg.get('final'))})
    print('Validation:',json.dumps({k:round(v,4) for k,v in result.items() if isinstance(v,float)},ensure_ascii=False),flush=True)
    if cfg.get('final'):
        # 用训练集和验证集重训最终模型；验证指标仍来自前面的 train-only 模型。
        import pandas as pd
        X_all=pd.concat([X_train,X_val],ignore_index=True)
        y_all=np.concatenate([y_train,y_val])
        model=create_model(cfg)
        model.fit(X_all,y_all)
        hidden_path=Path(cfg['data_dir'])/'hidden_test_features.csv'
        hidden=pd.read_csv(hidden_path)
        if 'sample_id' not in hidden:
            raise ValueError(f'{hidden_path} 缺少 sample_id 列')
        if 'label' in hidden:
            raise ValueError(f'{hidden_path} 不应包含 label 列')
        hidden_ids=hidden['sample_id']
        if hidden_ids.isna().any() or hidden_ids.duplicated().any():
            raise ValueError(f'{hidden_path} 的 sample_id 必须非空且唯一')
        X_hidden=hidden.drop(columns=['sample_id'])
        if set(X_hidden.columns)!=set(X_all.columns):
            raise ValueError('hidden test feature columns differ from train/validation')
        X_hidden=X_hidden[X_all.columns]
        hidden_pred=np.asarray(model.predict(X_hidden))
        if hidden_pred.ndim!=1 or len(hidden_pred)!=len(X_hidden):
            raise ValueError('hidden test predictions must be a one-dimensional vector matching the input rows')
        if not np.isin(hidden_pred,[0,1,2]).all():
            raise ValueError('hidden test predictions must contain only 0/1/2')
    name=datetime.now().strftime('%Y%m%d%H%M%S_%f')+'_'+cfg['model']
    root=Path(cfg['output_dir']);root.mkdir(parents=True,exist_ok=True)
    out=root/name;out.mkdir(exist_ok=False)
    with (out/'config.json').open('w',encoding='utf-8') as f: json.dump(cfg,f,indent=2,ensure_ascii=False)
    with (out/'result.json').open('w',encoding='utf-8') as f: json.dump(result,f,indent=2,ensure_ascii=False)
    joblib.dump(model,out/'model.pkl',compress=3)
    if cfg.get('final'):
        pd.DataFrame({'sample_id':hidden_ids,'label':hidden_pred}).to_csv(
            out/'predictions.csv',index=False,encoding='utf-8-sig')
    print('Saved:',out.resolve(),flush=True)
    return out,result

if __name__=='__main__':
    train(parse_arguments())
