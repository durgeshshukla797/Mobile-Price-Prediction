"""
Script to create and save the PowerTransformer used in training.
This should be run after the notebook training is complete.
"""
import pandas as pd
import pickle
from sklearn.preprocessing import PowerTransformer

# Load the dataset
df = pd.read_csv("mobile_price.csv")

# Recreate the preprocessing steps from the notebook
# Step 1: Create derived features
df['screen_area'] = df['sc_h'] * df['sc_w']
df['px_area'] = df['px_height'] * df['px_width']

# Step 2: Replace zeros
df['px_height'] = df['px_height'].replace(0, df['px_height'].mean())
df['sc_w'] = df['sc_w'].replace(0, df['sc_w'].mean())

# Step 3: Drop columns as done in notebook
df.drop(['sc_h', 'sc_w', 'px_height', 'px_width'], axis=1, inplace=True)

# Step 4: Feature selection (recreate the same selection)
from sklearn.feature_selection import SelectKBest, f_classif

df_copy = df.copy()
y = df_copy.pop('price_range')
X = df_copy

# Select features with p-value <= 0.1 (same as notebook)
feature_selector = SelectKBest(f_classif, k=10)
fit = feature_selector.fit(X, y)

p_values = pd.DataFrame(fit.pvalues_)
f_score = pd.DataFrame(fit.scores_)
input_variable_names = pd.DataFrame(X.columns)

summary_stats = pd.concat([input_variable_names, p_values, f_score], axis=1)
summary_stats.columns = ['input_variable', 'p_value', 'f_score']
selected_variable = summary_stats.loc[(summary_stats['p_value'] <= 0.1)]

X_selected = df[selected_variable.input_variable]

# Step 5: Create and fit PowerTransformer on screen_area and px_area
pt = PowerTransformer(copy=False)
pt.fit(X_selected[['screen_area', 'px_area']])

# Save the PowerTransformer
with open("power_transformer.pkl", "wb") as f:
    pickle.dump(pt, f)

print("PowerTransformer saved successfully!")
print(f"Features transformed: ['screen_area', 'px_area']")
print(f"Selected features: {list(X_selected.columns)}")

