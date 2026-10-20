"""Build and execute notebooks/01_eda.ipynb (outputs saved in the notebook).

    python scripts/make_eda_notebook.py
"""

import nbformat
from nbclient import NotebookClient

md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

cells = [
    md("# StreamGuard EDA: credit-card fraud\n\nKaggle `mlg-ulb/creditcardfraud`: 284,807 "
       "transactions over two days, `Time` in seconds since the first one, `V1..V28` PCA "
       "components, `Amount`, `Class` (1 = fraud). These findings decide the metric and the split."),
    code("import numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
         "df = pd.read_csv('../data/raw/creditcard.csv')\n"
         "print(df.shape); df.head(3)"),
    md("## 1. Class balance"),
    code("counts = df['Class'].value_counts()\n"
         "print(counts.to_string())\n"
         "print(f\"fraud rate: {100 * df['Class'].mean():.3f}%\")\n"
         "print(f\"accuracy of always predicting 'not fraud': {100 * (1 - df['Class'].mean()):.2f}%\")"),
    md("## 2. Time structure: about 48 hours, with a daily cycle"),
    code("df['hour'] = df['Time'] // 3600\n"
         "by_hour = df.groupby('hour').agg(txns=('Class', 'size'), frauds=('Class', 'sum'))\n"
         "by_hour['fraud_rate_pct'] = 100 * by_hour['frauds'] / by_hour['txns']\n"
         "print(f\"span: {df['Time'].max() / 3600:.1f} hours\")\n"
         "fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)\n"
         "ax[0].bar(by_hour.index, by_hour['txns']); ax[0].set_ylabel('transactions')\n"
         "ax[1].bar(by_hour.index, by_hour['fraud_rate_pct'], color='tab:red')\n"
         "ax[1].set_ylabel('fraud rate %'); ax[1].set_xlabel('hour since start')\n"
         "plt.tight_layout(); plt.show()\n"
         "by_hour.sort_values('fraud_rate_pct', ascending=False).head(5)"),
    md("## 3. Amount by class (log scale)"),
    code("fig, ax = plt.subplots(figsize=(8, 3.5))\n"
         "bins = np.logspace(-2, 4.5, 60)\n"
         "for c, label in [(0, 'legit'), (1, 'fraud')]:\n"
         "    ax.hist(df.loc[df['Class'] == c, 'Amount'] + 0.01, bins=bins, density=True,\n"
         "            alpha=0.6, label=label)\n"
         "ax.set_xscale('log'); ax.set_xlabel('Amount + 0.01'); ax.legend(); plt.show()\n"
         "df.groupby('Class')['Amount'].describe()"),
    md("## 4. Which V-features separate the classes"),
    code("corr = df[[f'V{i}' for i in range(1, 29)] + ['Amount']].corrwith(df['Class'])\n"
         "corr.abs().sort_values(ascending=False).head(10).to_frame('|corr with Class|')"),
    md("## 5. Same-second ties (matters for streaming features)"),
    code("dup = df['Time'].duplicated(keep=False).mean()\n"
         "print(f\"transactions sharing a timestamp with another: {100 * dup:.1f}%\")\n"
         "cents = df['Amount'] * 100\n"
         "# tolerance: 0.29 * 100 is 28.999999999999996 in floating point\n"
         "print(f\"amounts with more than 2 decimals: {((cents - cents.round()).abs() > 1e-6).sum()}\")"),
    md("## Findings that drive the design\n\n"
       "1. **Severe imbalance (0.17% fraud).** Always predicting 'not fraud' is 99.83% accurate, "
       "so accuracy is useless and ROC-AUC is inflated by the huge number of true negatives. "
       "We optimise and report **PR-AUC**.\n"
       "2. **The data is a two-day time series with a daily cycle**, and the fraud rate varies by "
       "hour (highest in the low-traffic night hours). Production predicts the future from the past, "
       "so we use a **time-based split** (70/15/15 by Time), never a random one.\n"
       "3. **Hour of day is informative**, because traffic and fraud rate follow different daily "
       "patterns; `hour_of_day` is a feature.\n"
       "4. **A handful of PCA components carry most of the signal** (V17, V14, V12, V10 have the "
       "largest correlation with Class). Tree models handle these non-linear, anonymised "
       "features well, so LightGBM, with logistic regression as a baseline.\n"
       "5. **Many transactions share a timestamp, and amounts have at most 2 decimals.** Streaming "
       "windows count only earlier arrivals, and amounts are summed as integer cents so offline and "
       "online (Redis) features match exactly."),
]

nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {
    "name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=600, kernel_name="python3",
               resources={"metadata": {"path": "notebooks"}}).execute()
nbformat.write(nb, "notebooks/01_eda.ipynb")
print("wrote notebooks/01_eda.ipynb")
