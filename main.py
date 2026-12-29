import numpy as np
from torch import nn
import torch
import csv
import statistics

SPLIT = 120000

def create_dataset(dataset, start, stop, median_rev_util, median_income, median_dti, rev_util_percentile, dti_percentile):
  X = []
  y = []

  for i in range(start, stop):
    row = dataset[i]

    revolving_util = 0.0
    if float(row['RevolvingUtilizationOfUnsecuredLines']) >= rev_util_percentile:
      revolving_util = median_rev_util
    else:
      revolving_util = float(row['RevolvingUtilizationOfUnsecuredLines'])

    age = float(row['age'])/100

    monthly_income = strange_income = 0.0
    if row['MonthlyIncome'].upper() != 'NA' and float(row['MonthlyIncome']) > 10:
      # Includes strange codes (1.0, 0.0 ect)
      monthly_income = float(row['MonthlyIncome'])/1000
    else:
      monthly_income = median_income/1000
      strange_income = 1.0

    debt_ratio = 0.0

    if strange_income == 1.0 or float(row['DebtRatio']) >= dti_percentile:
      debt_ratio = median_dti
    else:
      debt_ratio = float(row['DebtRatio'])

    days_past_due_30_59 = days_past_due_60_89 = days_past_due_90 = 0.0
    sp_code_30_59 = sp_code_60_89 = sp_code_90 = 0.0
    col_30_59 = row['NumberOfTime30-59DaysPastDueNotWorse']
    col_60_89 = row['NumberOfTime60-89DaysPastDueNotWorse']
    col_90    = row['NumberOfTimes90DaysLate']
    if col_30_59 == '96' or col_30_59 == '98':
      sp_code_30_59 = 1.0
    else:
      days_past_due_30_59 = float(col_30_59)

    if col_60_89 == '96' or col_60_89 == '98':
      sp_code_60_89 = 1.0
    else:
      days_past_due_60_89 = float(col_60_89)

    if col_90 == '96' or col_90 == '98':
      sp_code_90 = 1.0
    else:
      days_past_due_90 = float(col_90)

    quant_credits_lines = float(row['NumberOfOpenCreditLinesAndLoans'])/10
    quant_estate_loans = float(row['NumberRealEstateLoansOrLines'])/10

    quant_dependents = missing_qd = 0.0
    if row['NumberOfDependents'].upper() != 'NA':
      quant_dependents = float(row['NumberOfDependents'])
    else:
      missing_qd = 1.0

    X.append([
      revolving_util,
      age,
      monthly_income,        strange_income,
      debt_ratio,
      days_past_due_30_59,   sp_code_30_59,
      days_past_due_60_89,   sp_code_60_89,
      days_past_due_90,      sp_code_90,
      quant_credits_lines,
      quant_estate_loans,
      quant_dependents,      missing_qd
    ])
    y.append([float(row['SeriousDlqin2yrs'])])

  X = torch.tensor(X, dtype=torch.float32)
  y = torch.tensor(y, dtype=torch.float32)

  return X, y


income_data = []
dti_data = []
revolving_util_data = []
median_income = median_dti = median_rev_util = 0.0
dti_p_98 = rev_util_p_99_8 = 0.0

data = []
with open("D:\\Programming\\Python\\Projects\\ML\\Give Me Some Credit\\gmsc_dataset.csv", "r") as file:
  rows = csv.DictReader(file)
  for row in rows:
    data.append(row)

for i in range(len(data)):
  if i >= SPLIT:
    break 
  row = data[i]

  if row['MonthlyIncome'].upper() != 'NA' and float(row['MonthlyIncome']) >= 10.0:
    income_data.append(float(row['MonthlyIncome']))
    dti_data.append(float(row['DebtRatio']))

  revolving_util_data.append(float(row['RevolvingUtilizationOfUnsecuredLines']))

median_income = statistics.median(income_data)
median_dti = statistics.median(dti_data)
median_rev_util = statistics.median(revolving_util_data)

dti_p_98 = np.percentile(np.array(dti_data, dtype=np.float32), 98)
rev_util_p_99_8 = np.percentile(np.array(revolving_util_data, dtype=np.float32), 99.8)

print(dti_p_98, rev_util_p_99_8)


# TRAIN

X_train, y_train = create_dataset(
  dataset=data,
  start=0,
  stop=SPLIT,
  median_rev_util=median_rev_util,
  median_income=median_income,
  median_dti=median_dti,
  rev_util_percentile=rev_util_p_99_8,
  dti_percentile=dti_p_98
)

class LogsticRegression (nn.Module):
  def __init__(self):
    super().__init__()
    self.linear = nn.Linear(in_features=15, out_features=1)

  def forward(self, x):
    return self.linear(x)

model = LogsticRegression()

# pos_weight:
#   13.3 to get value centered by 50%
#   1.0 to get actual value
# For instance actual value 27% turns into 83% in 50%-centered model
crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([13.3], dtype=torch.float32))
optimizer = torch.optim.SGD(model.parameters(), lr = 0.1, weight_decay=0.01)

epochs = 5000

for epoch in range(epochs):
  optimizer.zero_grad()
  logit = model(X_train)
  loss = crit(logit, y_train)
  loss.backward()
  optimizer.step()
  if not (epoch+1)%500:
    print(loss)

weights = model.linear.weight
bias = model.linear.bias

np_weights = weights.detach().numpy()
np_bias = bias.detach().numpy()

for i in range(len(np_weights[0])):
  print(f"w{i+1} = {np_weights[0, i]}")
print(f"w0 = {np_bias[0]}")

# ====================================================

# TEST

X_test = []
y_test = []

X_test, y_test = create_dataset(
  dataset=data,
  start=SPLIT,
  stop=len(data),
  median_rev_util=median_rev_util,
  median_income=median_income,
  median_dti=median_dti,
  rev_util_percentile=rev_util_p_99_8,
  dti_percentile=dti_p_98
)

y_test_logits = X_test @ weights.T + bias
y_test_probs = torch.sigmoid(y_test_logits)

# ====================================================


a = torch.where(y_test == 1, y_test_probs, 1-y_test_probs)
nll = -torch.log(a).mean()


# ESTIMATING

import math

model.eval()
with torch.no_grad():
    y_test_logits = model(X_test)
    test_loss = crit(y_test_logits, y_test).item()

    y_test_probs = torch.sigmoid(y_test_logits).squeeze(1)
    y_true = y_test.squeeze(1)

    # 1. Baseline
    p_base = y_train.mean().clamp(1e-7, 1 - 1e-7)
    base_logit = torch.log(p_base / (1 - p_base)).expand_as(y_test_logits)
    baseline_loss = crit(base_logit, y_test).item()

    # 2. Accuracy, Precision, Recall, F1
    preds = (y_test_probs >= 0.5).float()
    tp = ((preds == 1) & (y_true == 1)).sum().item()
    fp = ((preds == 1) & (y_true == 0)).sum().item()
    fn = ((preds == 0) & (y_true == 1)).sum().item()
    tn = ((preds == 0) & (y_true == 0)).sum().item()

    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-12)

    # 3. ROC-AUC
    order = torch.argsort(y_test_probs, descending=True)
    y_sorted = y_true[order]

    pos = y_sorted.sum().item()
    neg = (len(y_sorted) - pos)

    if pos > 0 and neg > 0:
        tpr = torch.cumsum(y_sorted, dim=0) / pos
        fpr = torch.cumsum(1.0 - y_sorted, dim=0) / neg
        tpr = torch.cat([torch.zeros(1), tpr])
        fpr = torch.cat([torch.zeros(1), fpr])
        roc_auc = torch.trapz(tpr, fpr).item()
    else:
        roc_auc = float("nan")

    # NLL / crit
    p_true = torch.where(y_true == 1, y_test_probs, 1.0 - y_test_probs).clamp(1e-7, 1.0 - 1e-7)
    manual_nll = -torch.log(p_true).mean().item()
    rel_diff_pct = abs(manual_nll - test_loss) / max(test_loss, 1e-12) * 100

print(f"Test BCE Loss:     {test_loss:.5f} (baseline: {baseline_loss:.5f})")
print(f"ROC-AUC:           {roc_auc:.5f}")
print(f"Accuracy@0.5:      {accuracy:.4f}")
print(f"Precision/Recall:  {precision:.4f} / {recall:.4f} (F1: {f1:.4f})")
print(f"NLL diff / crit:  {rel_diff_pct:.6f}%")