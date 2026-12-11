<div align="center">

<img src="assets/amdor_logo.png" alt="AMDOR Analytics" width="230">

# Who Does the E-mail Actually Change?

### Uplift Modelling and Budget-Constrained Targeting on the Hillstrom E-mail Experiment

<br>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-2E8B57?style=for-the-badge)
![scikit-uplift](https://img.shields.io/badge/scikit--uplift-0.7-6A4C93?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-scoring%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Report](https://img.shields.io/badge/Report-21%20pages-B51963?style=for-the-badge&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)

**Experiment validation &nbsp;·&nbsp; Average effect &nbsp;·&nbsp; Heterogeneity tests &nbsp;·&nbsp; T-learner &nbsp;·&nbsp; Qini curve &nbsp;·&nbsp; Bootstrap &nbsp;·&nbsp; Meta-learners &nbsp;·&nbsp; Deployment**

<sub>

[**Question**](#-the-marketing-question) &nbsp;•&nbsp; [**Results**](#-eight-questions-eight-answers) &nbsp;•&nbsp; [**Plan**](#-the-campaign-plan) &nbsp;•&nbsp; [**Evidence**](#-the-evidence) &nbsp;•&nbsp; [**Method**](#-method) &nbsp;•&nbsp; [**Model**](#-the-model) &nbsp;•&nbsp; [**Run it**](#-run-it)

</sub>

**AMDOR Analytics Data Science Internship 2026 &nbsp;·&nbsp; Week 2 case study: Uplift Modelling for Email Marketing**

</div>

<br>

## 🎯 The marketing question

In March 2008 a retailer e-mailed two thirds of its **64,000 customers** (a men's or a women's merchandise e-mail) and held one third back, **chosen at random**. Two weeks later it recorded who visited the website, who bought and how much they spent. On average the e-mail worked. Next time, marketing can e-mail **30 % of the base (19,200 customers) at about USD 0.10 per e-mail**, so the useful question is narrower:

<table>
<tr>
<td>

**Which customers does the e-mail actually change, and which 30 % of the base should receive the next one?**

</td>
</tr>
</table>

This project answers it through one reproducible pipeline: **one supplied file → a check that the experiment is valid → the average effect → who reacts most → an uplift model → a test on customers the model never saw → a campaign list for any budget.**

> [!NOTE]
> A classical *response* model e-mails the customers most likely to visit, and many of them would visit anyway. An **uplift** model ranks customers by the **change** the e-mail causes: $\tau(x) = P(\text{visit} \mid \text{e-mail}, x) - P(\text{visit} \mid \text{no e-mail}, x)$. One customer is never seen both e-mailed and not e-mailed, so uplift is estimated for groups of similar customers, which the random assignment makes possible.

<p align="center"><img src="figures/fig00_customer_types.png" alt="Four types of customers: persuadables, sure things, lost causes, sleeping dogs" width="62%"><br><sub>The four types of customers. Only the <b>persuadables</b> visit because of the e-mail; an uplift model tries to put them at the top of the list.</sub></p>

<br>

## ❓ Eight questions, eight answers

| | Question | Answer | |
|:---:|---|---|:---:|
| **Q1** | **Is the experiment valid?** | Yes. Before the e-mail the two groups are alike: largest standardised difference **0.015** (limit 0.1), **0 of 18** differences significant, and whole distributions identical (Kolmogorov-Smirnov p = 0.78 and 0.80). Later differences are caused by the e-mail. | <sub>Fig. 1.1-1.2</sub> |
| **Q2** | **Does the e-mail work on average?** | Yes. The two-week visit rate rises from **10.6 % to 16.7 %**: **+6.1 points** (95 % CI 5.4 to 6.7; 5.1 to 7.1 on the hold-out), a relative risk of **1.57**. Purchases rise by 0.5 points. The e-mail creates more buyers, not bigger baskets (spend of buyers: Mann-Whitney p = 0.77). | <sub>Fig. 2.1</sub> |
| **Q3** | **Who reacts most?** | Customers who bought **both men's and women's items: +9.2 points**, women's-only buyers **+7.2**, men's-only buyers **+4.2**. After Holm's correction, recency, past spend, channel, area and being new **do not change the effect** (joint p = 0.90 for these interactions). | <sub>Fig. 2.2</sub> |
| **Q4** | **Does the version matter?** | Yes. The **men's e-mail works on every group** (+7.1 points on men's-only buyers, +12.2 on mixed buyers). The **women's e-mail barely moves men's-only buyers: +1.3 points** (0.3 to 2.4). | <sub>Fig. 2.3</sub> |
| **Q5** | **Does the model find the persuadables?** | Yes, on **19,200 hold-out customers used once**. The model's top tenth gains **+11.4 points**, almost twice the average, and its **top 30 % gains +8.4 points** (6.3 to 10.4) against 6.1 for a random 30 %. The hand-built Qini curve matches scikit-uplift (Qini AUC 0.052): **321 extra visits at 30 % against 234** at random. | <sub>Fig. 4.1-4.2</sub> |
| **Q6** | **Is the gain real?** | Yes. Gain over a random list **+2.3 points** (bootstrap 95 % CI **0.7 to 3.9**); only 0.3 % of 1,000 resamples fall at or below zero. On **20 different random hold-outs** the gain is positive **20 times out of 20** (mean +2.0, range 1.0 to 3.3). That is **about 445 more visits** on a 19,200 list, at the same cost. | <sub>Fig. 4.3-4.4</sub> |
| **Q7** | **Do complex models do better?** | No. On the same five folds, **logistic S-, T- and X-learners beat LightGBM**, even when it is tuned. A **two-flag rule** ("both, then women's only, then men's only") reaches the best mean Qini AUC (0.041), within the noise of the logistic learners. | <sub>Fig. 6.1</sub> |
| **Q8** | **Is it worth the money?** | Probably, but not proven. An extra visit costs **USD 1.64** in e-mails, and the campaign breaks even at a gross margin of **18 to 20 %** on the extra spend. Spend rests on few buyers, so **targeting did not measurably raise spend** (-0.77 to +0.70 USD per customer). The decision is justified on visits. | <sub>Fig. 4.5</sub> |

<table>
<tr>
<td width="50%" valign="top">

### 🧩 One thing drives the effect
The e-mail works on everybody, but **what a customer bought last year** is the only feature that changes how much. The model found the three purchase-mix groups by itself, and this sets a limit on what any model can learn from seven coarse features.

</td>
<td width="50%" valign="top">

### ⚖️ Simple beats complex
Logistic learners beat gradient boosting, and a **two-line rule** does as well as any model. The logistic T-learner is deployed because it also orders customers **inside** the large women's-only group; the rule stays as a validated fallback.

</td>
</tr>
</table>

<br>

## 📬 The campaign plan

| | Action | Evidence |
|:---:|---|---|
| **1** | 📋 **Send the next campaign to the 19,200 customers ranked highest** | Top 30 %: **84 extra visits per 1,000 e-mails against 61** at random. The ranked list is [`results/campaign_list_30pct.csv`](results/campaign_list_30pct.csv). |
| **2** | 🥇 **Order: mixed buyers, then women's only, then men's only** | +9.2, +7.2 and +4.2 points. Recency, spend, channel, area and being new add nothing beyond the margin of error. |
| **3** | ✉️ **Mind the version for men's-only buyers** | The men's e-mail gives them +7.1 points, the women's e-mail only +1.3. |
| **4** | 🎲 **Keep a random control group inside every campaign** | Without it the gain cannot be measured again, and the model cannot be checked. |
| **5** | 🔄 **Retrain the model after each send** | It learnt one campaign of 2008; customers and offers change. |
| **6** | 🛟 **Keep the two-flag rule as a fallback** | It matched the model under cross-validation and on the 20 random splits (the model wins 8 of 20). |
| **7** | 💰 **Judge the campaign on visits, and value it with the real margin** | Break-even margin 18 to 20 %; the spend data are too sparse to prove profitability below a 75 % margin. |
| **8** | 📈 **Choose the budget on the budget curve** | At 30 % the model brings **17 extra visits per 1,000 customers of the base against 12**; the advantage fades as the list approaches the whole base. |

<br>

## 📈 The evidence

<p align="center"><img src="figures/fig08_qini.png" alt="Qini curves of the model, the two-flag rule and a random list on the hold-out" width="80%"><br><b>The Qini curve</b> · <sub>extra visits as the list grows: 321 for the model at 30 % of the hold-out, against 234 at random</sub></p>

<table>
<tr>
<td width="50%" align="center"><img src="figures/fig04_segments.png" alt="Uplift of the visit rate by segment"><br><b>The effect by segment</b><br><sub>Q3 · only the purchase mix moves the effect</sub></td>
<td width="50%" align="center"><img src="figures/fig05_email_mix.png" alt="Uplift of the men's and women's e-mails by purchase mix"><br><b>Which e-mail works on whom</b><br><sub>Q4 · the men's e-mail works on every group</sub></td>
</tr>
<tr>
<td align="center"><img src="figures/fig07_deciles.png" alt="Real uplift by decile of predicted uplift on the hold-out"><br><b>Deciles and calibration</b><br><sub>Q5 · the top tenth gains 11.4 points</sub></td>
<td align="center"><img src="figures/fig09_gain30.png" alt="Bootstrap distribution of the gain of targeting"><br><b>How sure is the gain?</b><br><sub>Q6 · +2.3 points, 95 % CI 0.7 to 3.9</sub></td>
</tr>
<tr>
<td align="center"><img src="figures/fig12_learners_cv.png" alt="Normalised Qini AUC of six learners and the two-flag rule"><br><b>Six models and a two-line rule</b><br><sub>Q7 · five-fold cross-validation</sub></td>
<td align="center"><img src="figures/fig11_net_value.png" alt="Net value of 1,000 e-mails as a function of the gross margin"><br><b>Net value and margin</b><br><sub>Q8 · break-even at 18 to 20 %</sub></td>
</tr>
</table>

<sub>All 14 figures are in [`figures/`](figures) at 300 dpi, in the textbook layout of the notebook; [`figures/plot/`](figures/plot) holds the same figures without caption, for LaTeX, with their captions in `captions.json`.</sub>

<br>

## 📄 The report and the presentation

| Document | Content |
|---|---|
| [`report/AMDOR_Email_Uplift_Report_LaTeX.pdf`](report/AMDOR_Email_Uplift_Report_LaTeX.pdf) | **21 pages**: the brief, the experiment check, the average and segment effects, the baseline models, the hold-out evaluation, the meta-learners, the deployment, the model card and the limits |
| [`report/AMDOR_Email_Uplift_Report_to_Marketing.pdf`](report/AMDOR_Email_Uplift_Report_to_Marketing.pdf) | **One page** for marketing (headline, whom to e-mail, three actions, what not to claim), generated from the results; text in [`results/report_to_marketing.md`](results/report_to_marketing.md) |
| [`slides/AMDOR_Email_Uplift_Presentation.pptx`](slides/AMDOR_Email_Uplift_Presentation.pptx) | The Friday presentation, **17 slides** |

<br>

## 🧪 Method

```mermaid
flowchart LR
    A[(hillstrom_email_2008.csv<br/>64,000 customers)] --> B[Day 1 · Cleaning<br/>balance and KS tests]
    B --> C[Hold-out set aside<br/>19,200 customers]
    B --> D[Day 2 · Exploration<br/>44,800 customers]
    D --> E[Average effect<br/>segments, Holm, interactions]
    E --> F[Day 3 · Baselines<br/>average, two-flag rule, T-learner]
    F --> G[Day 4 · Hold-out, used once<br/>deciles, Qini, bootstrap]
    C --> G
    F --> H[Option 1<br/>S-, T-, X-learners x logistic, LightGBM]
    G --> I{{Day 5 · Report to marketing<br/>top 30 %: +8.4 points}}
    G --> J[Option 4 · Deployment<br/>joblib model, FastAPI, list script]
```

<details>
<summary><b>🧹 Data cleaning and experiment validation</b> <sub>(click to expand)</sub></summary>
<br>

The file is clean; the work of Day 1 is to prove that the comparison between the groups is fair. Every check is in Day 1 of the notebook (Tables 1.1 to 1.6).

| Check | Result |
|---|---|
| Missing values, impossible ranges | None |
| Identical rows | **6,562**, kept: the file has no customer ID, and customers with the same profile are expected |
| Labels | One spelling fixed ("Surburban" → "Suburban"), band labels cleaned, no row removed |
| Treatment | "Any e-mail" (men's or women's version) against "no e-mail", one 0/1 column |
| Arms | Shares of the three arms as designed (chi-square p = 0.90) |
| Balance before the e-mail | 18 standardised differences, largest **0.015**, none significant |
| Whole distributions | Past spend and recency: largest gaps 0.006 and 0.005 (KS p = 0.78 and 0.80) |
| Outcomes | Visit 10.6 % without e-mail; only 0.9 % of customers spend anything, too rare to model per customer |

</details>

<details>
<summary><b>🔒 Validation design: how the evaluation stays honest</b> <sub>(click to expand)</sub></summary>
<br>

- **The hold-out (30 %, 19,200 customers) is set aside before any exploration** and used **once**, in Day 4. The exploration, the baselines and Option 1 use only the 44,800 development customers.
- **Outcomes are never features.** The seven inputs are all known before the e-mail.
- **Uplift cannot be scored per customer**, so the model is judged on groups: real uplift by decile, Qini curve, uplift of the top 30 %, each with a 95 % bootstrap interval.
- **One split could be lucky**, so the 30 % decision is repeated on **20 different random hold-outs**.
- **Option 1 compares the models on the same five folds** of the development set, and the two-flag rule is re-derived inside each training fold, so the rule gets no unfair look at the answers.
- **`random_state = 42` everywhere**: every number is identical at each run.

</details>

<details>
<summary><b>📐 Models and scores</b> <sub>(click to expand)</sub></summary>
<br>

Five-fold cross-validation on the development set (Option 1). Normalised Qini AUC and uplift of the top 30 %, mean (sd) over the folds.

| Design | Base model | Qini AUC | Uplift at 30 % (points) |
|---|---|:---:|:---:|
| S-learner | Logistic regression | 0.033 (0.012) | 8.1 (0.7) |
| S-learner | LightGBM | 0.027 (0.010) | 7.8 (0.9) |
| **T-learner** | **Logistic regression** | **0.032 (0.012)** | **8.0 (1.2)** |
| T-learner | LightGBM | 0.007 (0.012) | 6.2 (0.8) |
| X-learner | Logistic regression | 0.034 (0.010) | 8.1 (1.2) |
| X-learner | LightGBM | 0.008 (0.009) | 6.5 (0.6) |
| Two-flag rule | re-derived in each fold | 0.041 | 8.7 |

Tuning does not change the verdict: the logistic regularisation hardly matters (0.032 for every C between 0.01 and 10), and constraining LightGBM to small trees triples its score (0.021) but leaves it below the logistic learners. The logistic T-learner is deployed: as good as the best designs, simple to explain, and able to order customers inside each purchase-mix group.

</details>

<details>
<summary><b>📊 Statistical approach</b> <sub>(click to expand)</sub></summary>
<br>

- **Standardised mean differences** ([Austin, 2009](https://doi.org/10.1002/sim.3697)) and **Kolmogorov-Smirnov tests** to check the randomisation.
- **Differences of proportions with 95 % intervals** for the average and segment effects, and a **Mann-Whitney test** on the spend of buyers.
- **Holm's correction** for multiple comparisons, and a **logistic interaction model with robust standard errors** ([MacKinnon and White, 1985](https://doi.org/10.1016/0304-4076(85)90158-7)), with Wald and likelihood-ratio tests of the interactions.
- **Two-model (T-learner) uplift**, then **S- and X-learners** ([Künzel et al., 2019](https://doi.org/10.1073/pnas.1804597116)) on logistic and LightGBM base models.
- **Qini curve built by hand**, cross-checked with scikit-uplift, and **bootstrap intervals** ([Efron, 1979](https://doi.org/10.1214/aos/1176344552)) on the curve and on the 30 % decision.
- **Net value as a function of the gross margin**, because the data contain spend but not margin.

</details>

<details>
<summary><b>📁 Repository structure</b> <sub>(click to expand)</sub></summary>
<br>

```
amdor-email-uplift/
├── email_uplift_targeting.ipynb       # Full analysis, Days 1 to 5 and Options 1 and 4, executed
├── uplift_model.py                    # Two-model uplift class, shared by the notebook, the API and the script
├── environment.yml                    # Conda environment with pinned versions
├── data/
│   └── hillstrom_email_2008.csv       # Dataset supplied with the brief
├── figures/                           # fig00 to fig13, 300 dpi, with caption
│   └── plot/                          # Same figures without caption, and captions.json
├── results/
│   ├── balance_table.csv              # Day 1, balance of the two groups
│   ├── uplift_by_segment_dev.csv      # Day 2, effect by segment
│   ├── decile_table_holdout.csv       # Day 4, real uplift by decile
│   ├── qini_table_holdout.csv         # Day 4, Qini curve
│   ├── repeated_splits.csv            # Day 4, twenty random hold-outs
│   ├── cv_learners.csv                # Option 1, six learners
│   ├── campaign_list_30pct.csv        # Option 4, the 19,200 customers to e-mail
│   ├── report_to_marketing.md         # Day 5, generated from the results
│   ├── summary.json                   # Headline numbers of the run
│   └── tables/                        # All 27 tables of the notebook, for LaTeX
├── models/
│   ├── uplift_two_model.joblib        # Final model, refitted on 64,000 customers
│   └── model_metadata.json            # Features, send cut-off, cost, seed
├── app/main.py                        # FastAPI scoring endpoint
├── scripts/make_campaign_list.py      # Campaign list for any budget
├── report/
│   ├── AMDOR_Email_Uplift_Report_LaTeX.pdf          # Project report, 21 pages
│   └── AMDOR_Email_Uplift_Report_to_Marketing.pdf   # One page for marketing
├── slides/
│   └── AMDOR_Email_Uplift_Presentation.pptx         # Friday presentation, 17 slides
├── assets/                            # amdor_logo.png; fonts/ (TeX Gyre, GUST Font License)
├── LICENSE
└── .gitignore
```

</details>

<br>

## 🤖 The model

| Field | Value |
|---|---|
| **Model** | Two-model (T-learner) uplift: two scikit-learn pipelines, one-hot encoding + scaling + logistic regression (C = 1) |
| **Inputs** | recency, history, mens, womens, newbie, zip_code, channel, all known before the e-mail |
| **Output** | predicted change of the two-week visit probability if e-mailed; **send** when uplift ≥ **0.0745** (top 30 % of the base) |
| **Training data** | Hillstrom 2008 experiment: development set of 44,800 customers, final refit on all 64,000 |
| **Hold-out results** | top 30 %: +8.4 points (6.3 to 10.4) against +6.1 at random; top tenth +11.4; Qini AUC 0.052 |
| **Intended use** | rank customers for an e-mail campaign of the same retailer and kind, with a control group kept |
| **Out of scope** | predicting one customer's behaviour, ranking by revenue, other products, channels or periods without retraining |
| **Fallback** | two-flag rule: mixed buyers, then women's only, then men's only |

The full model card is at the end of the notebook.

### Scoring one customer

```python
import json, sys, joblib, pandas as pd

sys.path.insert(0, ".")                              # makes uplift_model importable
model = joblib.load("models/uplift_two_model.joblib")
meta = json.load(open("models/model_metadata.json"))

c = pd.DataFrame([{"recency": 1, "history": 210, "mens": 1, "womens": 1,
                   "newbie": 1, "zip_code": "Urban", "channel": "Web"}])
p1, p0 = model.predict_parts(c)                      # P(visit) if e-mailed, if not
uplift = p1 - p0
print(uplift, uplift >= meta["send_cutoff_uplift"])  # [0.1194...] [ True] -> send
```

### Serving it as an API

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs to try it, or send:

```
POST /score
{"recency": 1, "history": 210, "mens": 1, "womens": 1, "newbie": 1, "zip_code": "Urban", "channel": "Web"}

-> {"p_visit_if_emailed": 0.2674, "p_visit_if_not_emailed": 0.148, "uplift": 0.1194,
    "decision": "send", "send_cutoff": 0.0745}
```

`GET /health` returns the status of the service and the model in use.

### Writing the campaign list for a budget

```bash
python scripts/make_campaign_list.py --input data/hillstrom_email_2008.csv --budget 0.30 --output results/campaign_list_30pct.csv
```

```
19,200 of 64,000 customers written to results/campaign_list_30pct.csv
expected extra visits (sum of predicted uplift): 1,662; cost of the list: $1,920
lowest uplift on the list: 0.0745
```

Change `--budget` (0 to 1) for another share of the base, and `--cost` for another price per e-mail. The input needs the seven feature columns; outcome columns, if present, are ignored.

<br>

## 🚀 Run it

**🐍 Anaconda and JupyterLab (recommended)**

The conda environment `amdor-email-uplift` (Python 3.11, conda-forge) is described in [`environment.yml`](environment.yml). Open **Anaconda Prompt**, go to the project folder and create it once:

```bash
git clone https://github.com/koffifidelek59-collab/amdor-email-uplift.git
cd amdor-email-uplift
conda env create -f environment.yml
```

Then, at each working session:

```bash
conda activate amdor-email-uplift
jupyter lab
```

Open `email_uplift_targeting.ipynb` and choose *Kernel > Restart Kernel and Run All Cells*. A full run takes about one minute on a laptop CPU, and every random step uses `random_state = 42`.

| Task | Command in Anaconda Prompt |
|---|---|
| Update the environment after a change of `environment.yml` | `conda env update -f environment.yml --prune` |
| Show the installed versions | `conda list -n amdor-email-uplift` |
| Use the environment from another Jupyter | `python -m ipykernel install --user --name amdor-email-uplift --display-name "Python (amdor-email-uplift)"` |
| Remove the environment | `conda env remove -n amdor-email-uplift` |

**☁️ Google Colab**

In a new Colab notebook, run `!git clone https://github.com/koffifidelek59-collab/amdor-email-uplift.git`, then `%cd amdor-email-uplift` and `!pip install scikit-uplift==0.7.0`, and open `email_uplift_targeting.ipynb` from that folder. The notebook reads the data, `uplift_model.py`, `app/main.py` and the figure fonts in `assets/fonts` with relative paths, so keep the folder structure unchanged.

> [!IMPORTANT]
> The numbers above hold with the versions pinned in `environment.yml`. The saved model `models/uplift_two_model.joblib` was written with scikit-learn 1.9.1; load it with the same version, or rerun the notebook to refit it.

<br>

## 📚 Data source and limits

- **`data/hillstrom_email_2008.csv`**, the **MineThatData E-Mail Analytics and Data Mining Challenge** file published by Kevin Hillstrom (2008) and supplied with the brief: 64,000 customers who bought in the last twelve months, randomly assigned in March 2008 to a men's e-mail, a women's e-mail or no e-mail, and followed for two weeks. No names, addresses or customer IDs. No other data is used.

> [!IMPORTANT]
> **One experiment**, one campaign of 2008, so the intervals are wide and customer behaviour has changed since · the model **ranks** customers, it **does not predict** what one customer will do · **visits, not revenue**: purchases are too rare to model and targeting did not measurably raise spend · **seven coarse features**, and the effect depends mainly on two purchase flags · **no sleeping dogs** were detected, so the model never advises against an e-mail because it would harm · the patterns describe **who** responded, **not why**.

The model helps marketing choose whom to e-mail. It does not replace a control group, and it must be checked and retrained after each campaign.

<br>

## 🛠 Tech stack

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-4051B5?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2E8B57?style=flat-square)
![scikit-uplift](https://img.shields.io/badge/scikit--uplift-6A4C93?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
![JupyterLab](https://img.shields.io/badge/JupyterLab-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Anaconda](https://img.shields.io/badge/Anaconda-44A833?style=flat-square&logo=anaconda&logoColor=white)
![LaTeX](https://img.shields.io/badge/LaTeX-008080?style=flat-square&logo=latex&logoColor=white)

</div>

<br>

## 📖 Key references

- Hillstrom, K. (2008). *The MineThatData E-Mail Analytics and Data Mining Challenge*. MineThatData.
- Rubin, D. B. (1974). Estimating causal effects of treatments in randomized and nonrandomized studies. *Journal of Educational Psychology*, 66(5), 688-701. [doi:10.1037/h0037350](https://doi.org/10.1037/h0037350)
- Künzel, S. R., Sekhon, J. S., Bickel, P. J., and Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*, 116(10), 4156-4165. [doi:10.1073/pnas.1804597116](https://doi.org/10.1073/pnas.1804597116)
- Gutierrez, P., and Gérardy, J.-Y. (2017). Causal inference and uplift modelling: a review of the literature. *Proceedings of Machine Learning Research*, 67, 1-13. [link](https://proceedings.mlr.press/v67/gutierrez17a.html)
- Devriendt, F., Moldovan, D., and Verbeke, W. (2018). A literature survey and experimental evaluation of the state-of-the-art in uplift modeling. *Big Data*, 6(1), 13-41. [doi:10.1089/big.2017.0104](https://doi.org/10.1089/big.2017.0104)
- Mitchell, M., et al. (2019). Model cards for model reporting. *Proceedings of FAT\* 2019*, 220-229. [doi:10.1145/3287560.3287596](https://doi.org/10.1145/3287560.3287596)

The full list is in the References section of the notebook.

<br>

## 👤 Author

<table>
<tr>
<td>

**KOUAME Koffi Fidèle**<br>
Data Science Intern, AMDOR Analytics (ID AMD-2026-47791) · 28 November to 20 December 2026<br>
MSc Energy and Green Hydrogen (System Analysis), WASCAL IMP-EGH

[![Email](https://img.shields.io/badge/Email-koffifidelek59%40gmail.com-EA4335?style=flat-square&logo=gmail&logoColor=white)](mailto:koffifidelek59@gmail.com)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Koffi%20Fidèle%20Kouame-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/koffi-fidele-kouame/)
[![GitHub](https://img.shields.io/badge/GitHub-koffifidelek59--collab-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/koffifidelek59-collab)

</td>
</tr>
</table>

<div align="center">

<sub>Code and documentation under the [MIT License](LICENSE) · data under the terms of their original source</sub>

⭐ **If this project is useful to you, consider giving it a star.**

</div>
