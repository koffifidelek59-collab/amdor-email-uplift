<img src="assets/amdor_logo.png" alt="AMDOR Analytics" width="220"/>

# Who Does the E-mail Actually Change? Uplift Modelling and Budget-Constrained Targeting

**AMDOR Analytics Data Science Internship 2026, week 2 case study: Uplift Modelling for Email Marketing.**
Author: KOUAME Koffi Fidèle, Data Science Intern (ID AMD-2026-47791).

## The question

A retailer e-mailed two thirds of its 64,000 customers in 2008 (a men's or a women's e-mail) and held one third back at
random. Marketing can e-mail 30 % of the base next time at about USD 0.10 per e-mail: **which customers does the e-mail
actually change, and whom should it go to?** Dataset: Hillstrom (2008), MineThatData E-Mail Analytics and Data Mining
Challenge, supplied with the brief.

## Main results

| Result | Value |
|---|---|
| Experiment validity | groups balanced before the e-mail: largest standardised difference 0.015 (threshold 0.1), 0 of 18 differences significant |
| Average effect (hold-out) | visit rate 10.6 % to 16.7 %: +6.1 points (95 % CI 5.1 to 7.1) |
| Who reacts most | bought both men's and women's items +9.2 points, women's only +7.2, men's only +4.2 |
| Top decile of the model | +11.4 points, almost twice the average |
| Top 30 % of the model | +8.4 points (6.3 to 10.4): 84 extra visits per 1,000 e-mails vs 61 at random |
| Gain over a random list | +2.3 points (0.7 to 3.9): about 445 more visits on a 19,200 list, same cost |
| Qini curve | built by hand, identical to scikit-uplift; 321 extra visits at 30 % vs 234 at random |
| Option 1 (S-, T-, X-learners) | logistic learners beat LightGBM; a two-flag rule does as well as any model |
| Option 4 (deployment) | saved model, FastAPI endpoint, campaign list script for any budget |
| Spend | no measurable gain from targeting: decision justified on visits only |

## Folder

```
amdor-email-uplift/
├── email_uplift_targeting.ipynb   the project notebook (executed): Days 1 to 5 and Options 1 and 4
├── uplift_model.py                two-model uplift class, used by the notebook, the API and the script
├── data/hillstrom_email_2008.csv  dataset supplied with the brief
├── figures/                       the 14 figures of the notebook (textbook layout, 300 dpi); plot/: the same without caption, for LaTeX
├── results/                       balance, segment, decile and Qini tables, CV results, summary.json, tables/ (all 27 tables, for LaTeX),
│                                  campaign_list_30pct.csv, report_to_marketing.md
├── models/                        uplift_two_model.joblib, model_metadata.json
├── app/main.py                    FastAPI scoring endpoint
├── scripts/make_campaign_list.py  campaign list for a given budget
├── assets/                        amdor_logo.png; fonts/ (TeX Gyre Pagella and Heros, GUST Font License) used by the figures
├── report/                        AMDOR_Email_Uplift_Report_LaTeX.pdf (21 pages) and AMDOR_Email_Uplift_Report_to_Marketing.pdf (one page)
├── slides/                        AMDOR_Email_Uplift_Presentation.pptx, the Friday presentation
└── environment.yml                conda environment with the pinned package versions
```

## Run it with Anaconda and JupyterLab

Open **Anaconda Prompt**, go to the project folder and create the environment once:

```
cd path\to\amdor-email-uplift
conda env create -f environment.yml
```

Then, at each working session:

```
conda activate amdor-email-uplift
jupyter lab
```

Open `email_uplift_targeting.ipynb` and choose *Kernel > Restart Kernel and Run All Cells*. A full run takes about one
minute on a laptop CPU; every random step uses `random_state = 42`, so the numbers are identical at each run.

## Score a customer (API)

```
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs, or send:

```
POST /score
{"recency": 1, "history": 210, "mens": 1, "womens": 1, "newbie": 1, "zip_code": "Urban", "channel": "Web"}
-> {"p_visit_if_emailed": 0.2674, "p_visit_if_not_emailed": 0.148, "uplift": 0.1194, "decision": "send", "send_cutoff": 0.0745}
```

## Write the campaign list for a budget

```
python scripts/make_campaign_list.py --input data/hillstrom_email_2008.csv --budget 0.30 --output results/campaign_list_30pct.csv
```

## Rules of the brief

`random_state = 42` everywhere; the hold-out (30 %, 19,200 customers) is set aside before the exploration and used once,
in Day 4; outcomes are never features; the 6,562 identical rows are kept (no customer ID); every number of the report is
computed by the notebook, and the report to marketing is generated from the results.

## Licence

MIT, see `LICENSE`.
