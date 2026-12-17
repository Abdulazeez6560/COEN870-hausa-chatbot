"""Prepare reviewed Hausa intent data and a separate evidence-grounded QA set.
Question review and answer review are separate. Unsupported reviewed questions can
train/evaluate an out-of-scope intent; they are not answer-generation examples.
Paraphrases sharing question_group_id remain in one split to reduce leakage.
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/dataset/COEN870_Hausa_Dataset_Reviewed_17-12-2026.csv"
OUT = ROOT / "data/dataset/splits"
def main():
    df = pd.read_csv(DATA).fillna('')
    required = {'id','hausa_question_reviewed','evidence_status','review_status','intent_label'}
    missing = required - set(df.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    for c in ['hausa_question_reviewed','review_status','intent_label','evidence_status']:
        df[c] = df[c].astype(str).str.strip()
    reviewed = df[(df.review_status.str.upper() == 'REVIEWED') & (df.hausa_question_reviewed != '') & (df.intent_label != '')].copy()
    print(f'Total scaffold rows: {len(df)}')
    print(f'Human-reviewed question rows: {len(reviewed)}')
    if reviewed.empty:
        print('No reviewed questions yet. Complete the Question Review sheet first; no splits created.')
        return
    print('Reviewed questions by intent:')
    print(reviewed.intent_label.value_counts().to_string())
    if 'question_group_id' not in reviewed.columns: reviewed['question_group_id'] = reviewed['id']
    reviewed['question_group_id'] = reviewed['question_group_id'].replace('', pd.NA).fillna(reviewed['id'])
    if reviewed.question_group_id.nunique() < 5:
        print(f'NOT READY: only {reviewed.question_group_id.nunique()} distinct reviewed question groups; at least five are required even for a minimal grouped split.')
        print('No train/validation/test files created. Do not run model training or report model metrics.')
        return
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    trainval_idx, test_idx = next(gss1.split(reviewed, groups=reviewed.question_group_id.astype(str)))
    trainval, test = reviewed.iloc[trainval_idx].copy(), reviewed.iloc[test_idx].copy()
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=43)
    tr_idx, val_idx = next(gss2.split(trainval, groups=trainval.question_group_id.astype(str)))
    train, val = trainval.iloc[tr_idx].copy(), trainval.iloc[val_idx].copy()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in [('train',train),('validation',val),('test',test)]:
        part.to_csv(OUT/f'{name}.csv', index=False)
        print(f'{name}: {len(part)} rows, {part.intent_label.nunique()} classes')
    if 'answer_review_status' in df.columns and 'hausa_reference_answer' in df.columns:
        qa = df[(df.review_status.str.upper() == 'REVIEWED') & (df.evidence_status.str.lower() == 'supported') & (df.answer_review_status.astype(str).str.upper().isin(['APPROVED','REVIEWED'])) & (df.hausa_reference_answer.astype(str).str.strip() != '')].copy()
        qa.to_csv(OUT/'supported_qa_reviewed.csv', index=False)
        print(f'Supported QA rows with separately approved answers: {len(qa)}')
    unsupported = reviewed[reviewed.evidence_status.str.lower().isin(['unsupported','unsupported_test','out_of_scope'])]
    unsupported.to_csv(OUT/'abstention_reviewed.csv', index=False)
    print(f'Reviewed unsupported/abstention examples: {len(unsupported)}')
    print('Warning: inspect class counts in each split. Very small classes cannot support reliable comparative claims.')
if __name__ == '__main__': main()
