"""Compare SVM and FastKAN on three Hausa text representations.

Representations: supervised c-TF-IDF, multilingual Model2Vec, and BERTopic topic
features. Run only after reviewed Hausa data and splits exist.
"""
from pathlib import Path
import json, time, warnings
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, normalize
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.feature_selection import SelectKBest, chi2

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT/'data/dataset/splits'
RESULTS = ROOT/'results/intent_classification'
MODEL2VEC_ID = 'minishlab/potion-multilingual-128M'
SEED = 42


def load_data():
    files = [SPLITS/f'{s}.csv' for s in ['train','validation','test']]
    if not all(p.exists() for p in files):
        raise FileNotFoundError('Run python -m src.prepare_hausa_dataset after completing human-reviewed Hausa rows.')
    frames = [pd.read_csv(p).fillna('') for p in files]
    for name, df in zip(['train','validation','test'],frames):
        if df.empty: raise ValueError(f'{name} split is empty.')
        if not (df.review_status.astype(str).str.upper() == 'REVIEWED').all():
            raise ValueError(f'{name} contains rows not marked REVIEWED.')
        if (df.hausa_question_reviewed.astype(str).str.strip() == '').any():
            raise ValueError(f'{name} contains blank Hausa questions.')
    return frames


def make_ctfidf(train_texts, all_texts, labels, max_features=4000):
    """Class-based TF-IDF weighting applied to individual document count vectors.
    IDF weights are estimated from class-aggregated documents using training labels only.
    """
    cv = CountVectorizer(ngram_range=(1,2), max_features=max_features, min_df=1)
    Xtr = cv.fit_transform(train_texts)
    # Aggregate training counts by class to obtain class-level documents.
    classes = sorted(set(labels))
    class_rows = np.vstack([np.asarray(Xtr[np.array(labels)==c].sum(axis=0)).ravel() for c in classes])
    class_df = (class_rows > 0).sum(axis=0)
    avg_len = max(class_rows.sum(axis=1).mean(), 1.0)
    # Standard c-TF-IDF inverse frequency over class documents.
    idf = np.log(1.0 + avg_len / np.maximum(class_df, 1))
    Xall = cv.transform(all_texts)
    return normalize(Xall.multiply(idf).tocsr()).toarray()


def make_model2vec(all_texts):
    try:
        from model2vec import StaticModel
    except ImportError as e:
        raise ImportError('Install model2vec: pip install model2vec') from e
    model = StaticModel.from_pretrained(MODEL2VEC_ID)
    return np.asarray(model.encode(all_texts), dtype=np.float32)


def make_bertopic(train_texts, all_texts):
    try:
        from bertopic import BERTopic
    except ImportError as e:
        raise ImportError('Install BERTopic: pip install bertopic') from e
    # Small-data fallback embedding avoids downloading another transformer.
    vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=1500)
    vectorizer.fit(train_texts)  # fit vocabulary on training questions only
    emb = vectorizer.transform(all_texts).toarray()
    from sklearn.decomposition import TruncatedSVD
    n_comp = min(50, max(2, emb.shape[1]-1), max(2, len(train_texts)-1))
    reducer = TruncatedSVD(n_components=n_comp, random_state=SEED)
    # Fit dimensionality reduction on training rows only.
    train_emb = reducer.fit_transform(emb[:len(train_texts)])
    held_emb = reducer.transform(emb[len(train_texts):]) if len(all_texts) > len(train_texts) else np.empty((0, train_emb.shape[1]))
    topic_model = BERTopic(embedding_model=None, verbose=False, calculate_probabilities=True,
                           min_topic_size=max(2, min(5, len(train_texts)//5)))
    topics, probs = topic_model.fit_transform(train_texts, embeddings=train_emb)
    # BERTopic transforms validation/test using its learned topic model.
    later_topics, later_probs = topic_model.transform(all_texts[len(train_texts):], embeddings=held_emb)
    topic_ids = sorted(set(topics) - {-1})
    if probs is not None and np.asarray(probs).ndim == 2:
        tr = np.asarray(probs)
        te = np.asarray(later_probs) if later_probs is not None else np.zeros((len(later_topics), tr.shape[1]))
        if te.shape[1] != tr.shape[1]:
            te = np.zeros((len(later_topics), tr.shape[1]))
        return np.vstack([tr,te]).astype(np.float32)
    # Topic one-hot features if BERTopic probabilities are unavailable.
    mapping = {t:i for i,t in enumerate(topic_ids)}
    X = np.zeros((len(all_texts), max(1,len(topic_ids)+1)), dtype=np.float32)
    for i,t in enumerate(list(topics)+list(later_topics)):
        X[i, mapping.get(t, len(topic_ids))] = 1.0
    return X


def fit_fastkan(X_train, y_train, X_val, y_val, X_test, n_classes):
    try:
        import torch
        from fastkan import FastKAN
    except ImportError as e:
        raise ImportError('Install PyTorch and FastKAN (see README setup instructions).') from e
    torch.manual_seed(SEED)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # Bound input width for memory/time when dense text features are high-dimensional.
    xtr = torch.tensor(X_train, dtype=torch.float32, device=device)
    xva = torch.tensor(X_val, dtype=torch.float32, device=device)
    xte = torch.tensor(X_test, dtype=torch.float32, device=device)
    ytr = torch.tensor(y_train, dtype=torch.long, device=device)
    model = FastKAN([xtr.shape[1], 64, n_classes]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    best, state, patience = float('inf'), None, 8
    for epoch in range(60):
        model.train(); opt.zero_grad(); loss = loss_fn(model(xtr), ytr); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): val_loss = loss_fn(model(xva), torch.tensor(y_val, dtype=torch.long, device=device)).item()
        if val_loss < best:
            best, state, patience = val_loss, {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}, 8
        else:
            patience -= 1
            if patience == 0: break
    if state: model.load_state_dict(state)
    model.eval()
    with torch.no_grad(): pred = model(xte).argmax(dim=1).cpu().numpy()
    return pred, device


def score(y_true, pred, labels):
    p,r,f,_ = precision_recall_fscore_support(y_true,pred,average='macro',zero_division=0)
    return {'accuracy':float(accuracy_score(y_true,pred)), 'macro_precision':float(p),
            'macro_recall':float(r), 'macro_f1':float(f),
            'confusion_matrix':confusion_matrix(y_true,pred,labels=labels).tolist()}


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    train,val,test = load_data()
    texts = [train.hausa_question_reviewed.tolist(), val.hausa_question_reviewed.tolist(), test.hausa_question_reviewed.tolist()]
    labels_raw = [train.intent_label.astype(str).tolist(), val.intent_label.astype(str).tolist(), test.intent_label.astype(str).tolist()]
    # Fit label vocabulary on training data only; never use held-out labels to preprocess.
    enc = LabelEncoder().fit(labels_raw[0])
    unseen = sorted(set(labels_raw[1] + labels_raw[2]) - set(enc.classes_))
    if unseen: raise ValueError(f'Validation/test contain classes absent from training: {unseen}. Add reviewed examples or revise grouped split.')
    ys = [enc.transform(y) for y in labels_raw]
    all_texts = texts[0]+texts[1]+texts[2]
    ytr,yv,yte = ys
    ntr,nv,nte = len(texts[0]),len(texts[1]),len(texts[2])
    representations = {}
    print('Building c-TF-IDF features...')
    representations['c-TF-IDF'] = make_ctfidf(texts[0],all_texts,labels_raw[0])
    print('Building Model2Vec multilingual features...')
    representations['Model2Vec'] = make_model2vec(all_texts)
    print('Building BERTopic features...')
    representations['BERTopic'] = make_bertopic(texts[0],all_texts)
    results=[]
    for rep,X in representations.items():
        Xtr,Xv,Xte = X[:ntr],X[ntr:ntr+nv],X[ntr+nv:]
        # Scale features for SVM/FastKAN; feature selection is fit on training only.
        if Xtr.shape[1] > 512:
            selector=SelectKBest(chi2,k=512)
            # chi2 requires nonnegative features; shift dense features if needed.
            mn=min(0.0,float(np.min(Xtr)))
            Xtr=selector.fit_transform(Xtr-mn,ytr); Xv=selector.transform(Xv-mn); Xte=selector.transform(Xte-mn)
        else:
            Xtr=normalize(Xtr); Xv=normalize(Xv); Xte=normalize(Xte)
        for model_name in ['SVM','FastKAN']:
            start=time.time()
            if model_name=='SVM':
                clf=SVC(C=1.0,kernel='linear',class_weight='balanced',random_state=SEED)
                clf.fit(Xtr,ytr); pred=clf.predict(Xte); device='cpu'
            else:
                pred,device=fit_fastkan(Xtr,ytr,Xv,yv,Xte,len(enc.classes_))
            metrics=score(yte,pred,list(range(len(enc.classes_))))
            row={'representation':rep,'classifier':model_name,'test_size':len(yte),'device':device,
                 'seconds':round(time.time()-start,3),**{k:v for k,v in metrics.items() if k!='confusion_matrix'}}
            results.append(row)
            (RESULTS/f'{rep.lower().replace("-","_")}_{model_name.lower()}_report.txt').write_text(
                classification_report(yte,pred,labels=list(range(len(enc.classes_))),target_names=enc.classes_,zero_division=0),encoding='utf-8')
            (RESULTS/f'{rep.lower().replace("-","_")}_{model_name.lower()}_confusion.json').write_text(json.dumps(metrics['confusion_matrix'],indent=2))
            print(row)
    pd.DataFrame(results).to_csv(RESULTS/'comparison.csv',index=False)
    (RESULTS/'class_labels.json').write_text(json.dumps(enc.classes_.tolist(),ensure_ascii=False,indent=2))
    print(f'Completed. Results: {RESULTS}')

if __name__=='__main__': main()
