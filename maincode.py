import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np

# Load data
train = pd.read_parquet("train_data.parquet")
test = pd.read_parquet("test_data.parquet")
events = pd.read_parquet("add_event.parquet")
trans = pd.read_parquet("add_trans.parquet")
offers = pd.read_parquet("offer_metadata.parquet")

# Print shapes
print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("Events shape:", events.shape)
print("Transactions shape:", trans.shape)
print("Offers shape:", offers.shape)

# Add is_train flag and combine
train["is_train"] = 1
test["is_train"] = 0
test["y"] = -1  # dummy target for merge
data = pd.concat([train, test], axis=0)

# Parse timestamps
data['id4'] = pd.to_datetime(data['id4'])
trans['f370'] = pd.to_datetime(trans['f370'])

# Before merging, check data types
print("Data id3 dtype:", data['id3'].dtype)
print("Offers id3 dtype:", offers['id3'].dtype)

# Convert id3 types

if data['id3'].isna().any():
    print("Warning: NaN values found in data['id3']. Filling with 'missing'.")
    data['id3'] = data['id3'].fillna('missing')
data['id3'] = data['id3'].astype(str)
offers['id3'] = offers['id3'].astype(str)

# Merge offers data
data = data.merge(offers[['id3', 'f376', 'id12', 'id13']], on='id3', how='left')

# Parse offer timestamps
data['id12'] = pd.to_datetime(data['id12'])
data['id13'] = pd.to_datetime(data['id13'])
data['offer_age_days'] = (data['id4'] - data['id12']).dt.days
data['offer_remaining_days'] = (data['id13'] - data['id4']).dt.days
data['f376'] = data['f376'].fillna(data['f376'].median())

# Update feature preparation
features = [col for col in train.columns if col not in ['y', 'id1', 'id2', 'id3', 'id4', 'id5', 'id12', 'id13']]  # Exclude all IDs and timestamps
X = train[features]
y = train['y']
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)


# Aggregate events data
events['click'] = events['id7'].notnull().astype(int)
event_agg = events.groupby(['id2', 'id3']).agg({
    'click': 'sum',
    'id4': ['count', 'max']
}).reset_index()

#change datatype to merge
event_agg['id2'] = event_agg['id2'].astype(str)
event_agg['id3'] = event_agg['id3'].astype(str)
event_agg.columns = ['id2', 'id3', 'total_clicks', 'total_impressions', 'last_impression_time']
event_agg['last_impression_time'] = pd.to_datetime(event_agg['last_impression_time'])
event_agg['ctr'] = event_agg['total_clicks'] / (event_agg['total_impressions'] + 1e-6)
data = data.merge(event_agg, on=['id2', 'id3'], how='left')
data['days_since_last_impression'] = (data['id4'] - data['last_impression_time']).dt.days
data['days_since_last_impression'] = data['days_since_last_impression'].fillna(-1)
data['total_clicks'] = data['total_clicks'].fillna(0)
data['total_impressions'] = data['total_impressions'].fillna(0)
data['ctr'] = data['ctr'].fillna(0)

# STEP 1: Limit high-cardinality id8 to top N industries
N_TOP_INDUSTRIES = 50

# 1. Get top N industries by total transaction amount
top_id8 = (
    trans.groupby('id8')['f367']
    .sum()
    .sort_values(ascending=False)
    .head(N_TOP_INDUSTRIES)
    .index
)

# 2. Filter to only those industries
trans_filtered = trans[trans['id8'].isin(top_id8)].copy()

# 3. Aggregate per (id2, id8)
trans_agg = (
    trans_filtered.groupby(['id2', 'id8'])['f367']
    .agg(total_spend='sum', trans_count='count')
    .reset_index()
)

# 4. Pivot safely
trans_pivot = trans_agg.pivot_table(
    index='id2',
    columns='id8',
    values=['total_spend', 'trans_count'],
    fill_value=0
)

# 5. Flatten columns: ('total_spend', 4203) → total_spend_id8_4203
trans_pivot.columns = [f"{col[0]}_id8_{col[1]}" for col in trans_pivot.columns]

# 6. Reset index
trans_pivot = trans_pivot.reset_index()

# 7. Ensure id2 is string (matches main data)
trans_pivot['id2'] = trans_pivot['id2'].astype(str)

print("trans_pivot shape:", trans_pivot.shape)
print("Estimated memory (MB):", trans_pivot.memory_usage(deep=True).sum() / 1024**2)

# 8. Merge into main dataset
data = data.merge(trans_pivot, on='id2', how='left')

# 9. Fill any missing values (from users without top industry transactions)
data = data.fillna(0)


# Create last purchase time feature
last_purchase = trans.groupby('id2')['f370'].max().reset_index().rename(columns={'f370': 'last_purchase_time'})
last_purchase['id2'] = last_purchase['id2'].astype(str)
data = data.merge(last_purchase, on='id2', how='left')
data['days_since_last_purchase'] = (data['id4'] - data['last_purchase_time']).dt.days
data['days_since_last_purchase'] = data['days_since_last_purchase'].fillna(-1)
data.drop(columns=['last_purchase_time'], inplace=True)

# Split back to train and test
train = data[data['is_train'] == 1].drop(columns=['is_train'])
test = data[data['is_train'] == 0].drop(columns=['is_train', 'y'])

# Prepare features & label
features = [col for col in train.columns if col not in ['y', 'id1', 'id2', 'id3', 'id4', 'id5', 'id12', 'id13']]
X = train[features]
y = train['y']
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Save id2 for MAP@7 evaluation
id2_all = train['id2'].reset_index(drop=True)
_, id2_val = train_test_split(id2_all, test_size=0.2, random_state=42)
id2_val = id2_val.reset_index(drop=True)

# Preprocessing function
def preprocess_data(train_df, val_df, test_df):
    from sklearn.preprocessing import LabelEncoder

    all_data = pd.concat([train_df, val_df, test_df], axis=0)
    for col in all_data.columns:
        if col in ['id1', 'id2', 'id3', 'id4', 'id5', 'id12', 'id13']:
            continue
        if all_data[col].dtype == 'object' or all_data[col].dtype.name == 'category':
            le = LabelEncoder()
            all_data[col] = le.fit_transform(all_data[col].astype(str))
        elif all_data[col].dtype == 'bool':
            all_data[col] = all_data[col].astype(int)
        elif all_data[col].isnull().any():
            all_data[col] = all_data[col].fillna(all_data[col].median())

    # Split back
    train_rows = len(train_df)
    val_rows = len(val_df)
    train_df_processed = all_data.iloc[:train_rows].copy()
    val_df_processed = all_data.iloc[train_rows:train_rows + val_rows].copy()
    test_df_processed = all_data.iloc[train_rows + val_rows:].copy()

    return train_df_processed, val_df_processed, test_df_processed


# Apply preprocessing
X_train, X_val, test = preprocess_data(X_train, X_val, test)
X, _, test = preprocess_data(X, X, test)
print(X_train.dtypes.value_counts())


# Define MAP@7 function
def map_at_k(y_true, y_pred, id2_series, k=7):
    df = pd.DataFrame({'id2': id2_series, 'y_true': y_true, 'y_pred': y_pred})
    df['y_true'] = pd.to_numeric(df['y_true'], errors='coerce').fillna(0).astype(int)  # <- This line added
    map_scores = []
    for _, group in df.groupby('id2'):
        group = group.sort_values('y_pred', ascending=False).head(k)
        y_true = group['y_true'].values
        if sum(y_true) == 0:
            continue
        precision_at_k = [sum(y_true[:i+1]) / (i+1) for i in range(min(k, len(y_true))) if y_true[i] == 1]
        map_scores.append(np.mean(precision_at_k) if precision_at_k else 0)
    return np.mean(map_scores) if map_scores else 0


# Train LightGBM Model
# Convert y_train to numeric (if not already)
y_train = pd.to_numeric(y_train, errors='coerce')

# Sanity check
assert y_train.isin([0, 1]).all(), "❌ y_train contains non-binary values"

# Now calculate class weight
pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
model = lgb.LGBMClassifier(
    objective='binary',
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=31,
    min_child_samples=20,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    scale_pos_weight=pos_weight,
    random_state=42
)

# Exclude non-numeric + identifier columns
exclude_cols = ['id1', 'id2', 'id3', 'id4', 'id5', 'id12', 'id13']
features = [col for col in X_train.columns if col not in exclude_cols and X_train[col].dtype in ['int64', 'float64', 'bool']]

# Apply clean feature subset
X_train = X_train[features]
X_val = X_val[features]

print("Remaining dtypes before training:")
print(X_train.dtypes.value_counts())

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric='average_precision',
    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=True)]
)

# Evaluate MAP@7
val_preds = model.predict_proba(X_val)[:, 1]
map7 = map_at_k(y_val.reset_index(drop=True), val_preds, id2_val)
print(f"Validation MAP@7: {map7:.4f}")

# Train final model
final_model = lgb.LGBMClassifier(
    objective='binary',
    n_estimators=model.best_iteration_,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=31,
    min_child_samples=20,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    scale_pos_weight=pos_weight,
    random_state=42
)


X, _, test = preprocess_data(X, X.iloc[:1], test)
final_model.fit(X[features], y)
# Create submission
# Assume `test` contains the original columns: id1, id2, id3, id4
test['pred'] = final_model.predict_proba(test[features])[:, 1]

# Format the date from id4 → dd/mm/yy
test['event_dt'] = pd.to_datetime(test['id4']).dt.strftime('%d/%m/%y')

import pandas as pd

# Load the submission template
submission_template = pd.read_csv("685404e30cfdb_submission_template.csv")

# Ensure 'id1' in both is string (if not already)
submission_template['id1'] = submission_template['id1'].astype(str)
test['id1'] = test['id1'].astype(str)

# Prepare the predictions dataframe
predictions = test[['id1', 'pred']]

# Merge predictions into the template without changing order
submission_final = submission_template.merge(predictions, on='id1', how='left', sort=False)

# If any predictions are missing (id1 in template but not in predictions), fill with 0
submission_final['pred'] = submission_final['pred'].fillna(0)

# Save to CSV
submission_final.to_csv("final_submission.csv", index=False)
