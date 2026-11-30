import pandas as pd

train = pd.read_csv('SkinLesionTriage_share/data/processed/train_split.csv')
val = pd.read_csv('SkinLesionTriage_share/data/processed/val_split.csv')
test = pd.read_csv('SkinLesionTriage_share/data/processed/test_split.csv')

print('=== COLUMN NAMES ===')
print('Train:', list(train.columns))

print('\n=== SPLIT SIZES ===')
lid = 'lesion_id'
print(f'Train: {len(train)} images, {train[lid].nunique()} lesions')
print(f'Val:   {len(val)} images, {val[lid].nunique()} lesions')
print(f'Test:  {len(test)} images, {test[lid].nunique()} lesions')

t_l = set(train[lid]); v_l = set(val[lid]); te_l = set(test[lid])
print('\n=== LEAKAGE CHECK ===')
print(f'Train-Val overlap:  {len(t_l & v_l)}')
print(f'Train-Test overlap: {len(t_l & te_l)}')
print(f'Val-Test overlap:   {len(v_l & te_l)}')

print('\n=== CLASS DISTRIBUTION ===')
for name, df in [('Train', train), ('Val', val), ('Test', test)]:
    dist = df['dx'].value_counts()
    print(f'{name}:')
    for cls in sorted(dist.index):
        print(f'  {cls}: {dist[cls]} ({dist[cls]/len(df)*100:.1f}%)')

print('\n=== MISSING DATA ===')
for name, df in [('Train', train), ('Val', val), ('Test', test)]:
    a_null = df['age'].isnull().sum()
    s_null = df['sex'].isnull().sum()
    l_null = df['localization'].isnull().sum()
    print(f'{name}: age_null={a_null}, sex_null={s_null}, loc_null={l_null}')

print('\n=== STRATIFICATION CHECK ===')
for name, df in [('Train', train), ('Val', val), ('Test', test)]:
    nv_pct = (df['dx']=='nv').sum() / len(df) * 100
    mel_pct = (df['dx']=='mel').sum() / len(df) * 100
    print(f'{name}: nv={nv_pct:.1f}%, mel={mel_pct:.1f}%')
