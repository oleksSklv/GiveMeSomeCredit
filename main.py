import numpy as np
from torch import nn
import torch
import csv
import statistics
import math

SPLIT = 120000
DTI_PERCENTILE = 98
REV_UTIL_PERCENTILE = 99.8

TRESHOLD = 0.66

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
    if row['MonthlyIncome'].upper() != 'NA' and float(row['MonthlyIncome']) >= 10:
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

dti_p_98 = np.percentile(
  np.array(dti_data, dtype=np.float32),
  DTI_PERCENTILE
)
rev_util_p_99_8 = np.percentile(
  np.array(revolving_util_data, dtype=np.float32),
  REV_UTIL_PERCENTILE
)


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
#   13.3 to get calibrated model whose values is centered by 50%
#   1.0 to get actual values (treshold = 0.66 works only for calibrated model)
# For instance actual value 27% turns into 83% in calibrated model
crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([13.3], dtype=torch.float32))
optimizer = torch.optim.SGD(model.parameters(), lr = 0.09, weight_decay=0.01)

epochs = 7000

for epoch in range(epochs):
  optimizer.zero_grad()
  logit = model(X_train)
  loss = crit(logit, y_train)
  loss.backward()
  optimizer.step()
  if not (epoch+1)%500:
    print(f"Epoch {epoch+1:<5} -- Loss: {round(loss.item(), 4)}")

weights = model.linear.weight
bias = model.linear.bias

np_weights = weights.detach().numpy()
np_bias = bias.detach().numpy()

print(" -- RESULTS -- ")
for i in range(len(np_weights[0])):
  print(f"w{i+1:<5}|   {np_weights[0, i]}")
print(f"b{' '*5}|   {np_bias[0]}")


# TEST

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


# ESTIMATING

'''
Thresh |     Acc | >> Prec |  >> Rec |   >> F1 |     TP |     FP |     FN
------------------------------------------------------------------------
  0.50 |  0.8216 |  0.2365 |  0.7260 |  0.3567 |   1484 |   4792 |    560
  0.52 |  0.8374 |  0.2529 |  0.7094 |  0.3729 |   1450 |   4283 |    594
  0.54 |  0.8521 |  0.2690 |  0.6820 |  0.3858 |   1394 |   3788 |    650
  0.56 |  0.8665 |  0.2880 |  0.6512 |  0.3993 |   1331 |   3291 |    713
  0.58 |  0.8781 |  0.3063 |  0.6238 |  0.4109 |   1275 |   2887 |    769
  0.60 |  0.8892 |  0.3292 |  0.6037 |  0.4261 |   1234 |   2514 |    810
  0.62 |  0.8979 |  0.3499 |  0.5807 |  0.4367 |   1187 |   2205 |    857
  0.64 |  0.9038 |  0.3664 |  0.5641 |  0.4442 |   1153 |   1994 |    891
  0.66 |  0.9081 |  0.3789 |  0.5450 |  0.4470 |   1114 |   1826 |    930   <-----   Here the best value for F1-score
  0.68 |  0.9118 |  0.3898 |  0.5215 |  0.4461 |   1066 |   1669 |    978
  0.70 |  0.9162 |  0.4062 |  0.4966 |  0.4468 |   1015 |   1484 |   1029
  0.72 |  0.9198 |  0.4202 |  0.4677 |  0.4427 |    956 |   1319 |   1088
  0.74 |  0.9225 |  0.4320 |  0.4354 |  0.4337 |    890 |   1170 |   1154
  0.76 |  0.9245 |  0.4417 |  0.4095 |  0.4250 |    837 |   1058 |   1207
  0.78 |  0.9268 |  0.4560 |  0.3850 |  0.4175 |    787 |    939 |   1257
  0.80 |  0.9287 |  0.4701 |  0.3620 |  0.4091 |    740 |    834 |   1304
  0.82 |  0.9304 |  0.4850 |  0.3400 |  0.3998 |    695 |    738 |   1349
  0.84 |  0.9317 |  0.4981 |  0.3185 |  0.3885 |    651 |    656 |   1393
  0.86 |  0.9326 |  0.5093 |  0.2945 |  0.3732 |    602 |    580 |   1442
  0.88 |  0.9338 |  0.5268 |  0.2740 |  0.3605 |    560 |    503 |   1484
  0.90 |  0.9344 |  0.5406 |  0.2476 |  0.3396 |    506 |    430 |   1538
'''

model.eval()
with torch.no_grad():
  y_test_logits = model(X_test)
  test_loss = crit(y_test_logits, y_test).item()

  y_test_probs = torch.sigmoid(y_test_logits).squeeze(1)
  y_true = y_test.squeeze(1)

  # утворюємо прогнози дефолт/ні
  preds = (y_test_probs >= TRESHOLD).float()
  
  # Calculation TP / FP / FP / FN
  tp = ((preds == 1) & (y_true == 1)).sum().item()
  fp = ((preds == 1) & (y_true == 0)).sum().item()
  fn = ((preds == 0) & (y_true == 1)).sum().item()
  tn = ((preds == 0) & (y_true == 0)).sum().item()

  # Accuracy, Precision, Recall, F1
  accuracy = (tp + tn) / max(len(y_true), 1)
  precision = tp / max(tp + fp, 1)
  recall = tp / max(tp + fn, 1)
  f1 = (2 * precision * recall) / max(precision + recall, 1e-12)

  # ROC-AUC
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

print("\n --- STATS ---")
print(f"Threshold:         {TRESHOLD}")
print(f"ROC-AUC:           {roc_auc:.5f}")
print(f"Accuracy:          {accuracy:.4f}")
print(f"Precision/Recall:  {precision:.4f} / {recall:.4f} (F1: {f1:.4f})")