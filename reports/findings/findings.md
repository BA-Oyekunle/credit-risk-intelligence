## Analysis 1 — How does default risk differ by loan purpose?

### Business question
Are borrowers taking loans for certain purposes more likely to default?

### Method
Grouped loans by `purpose` and percentage default rate for each group.

### Results
Overall Default - 77,673
% of Default - 19.61%

## Default by loan Purpose
| Purpose | Loans | Default Rate (%) |
|---|---|---|
| small_business | 5,701| 29.45 |
| moving | 2,854 | 23.48 |
| renewable_energy| 329 | 23.40 |
| medicals| 4,196 | 21.71 |
| others | 21,185 | 21.22 |
| debt_consolidation  | 234,507 | 20.74 |
| house | 2,201| 19.72 |
| vacation | 2,452 | 18.92 |
| home_improvement | 24,030 | 17.01 |
| credit_card | 83,019 | 16.71 |
| major_purchase | 8,790 | 16.47 |
| educational | 257 | 16.34 |
| car | 4,697 | 13.48 |
| wedding | 1812 | 12.09|

### Key insights
- **Highest risk:** Small business loans default at **29.45%**, about 10 points above the overall average of 19.6%. Moving (23.48%) and renewable energy (23.40%) follow.
- **Lowest risk:** wedding loans default at only **12.09%**, followed by car loans at 13.48%.
- **Largest segment:** debt consolidation makes up **59.2%** of all loans (234,507), with a default rate of 20.74%, slightly above average. Because of its size, it accounts for roughly 63% of all defaults.
- **Second largest:** credit card loans are 21.0% of the portfolio and default at only 16.71%, below average.
- **Small samples:** renewable energy (329 loans) and educational (257 loans) are too small to draw firm conclusions.

### Business recommendation
Small business loans may need stricter approval criteria or higher pricing, since they default at roughly 1.5 times the average rate. Because debt consolidation drives most of the portfolio's defaults, even an improvement in screening there would have the biggest impact. Wedding, car, and credit card borrowers could be offered better terms.

## Analysis 2 — Does income level affect default risk?

### Business question
Are lower-income borrowers more likely to default?

### Method
Split borrowers into five equal-sized income bands (quintiles, about 79,000 loans each) and compared the default rate in each.

### Results

| Income Group | Income Range ($) | Loans | Default Rate (%) |
|---|---|---|---|
| Very Low | 0 – 42,000 | 83,367 | 24.41 |
| Low | 42,008 – 55,500 | 75,117 | 21.57 |
| Medium | 55,510 – 72,000 | 81,529 | 19.80 |
| High | 72,002 – 97,000 | 76,878 | 17.18 |
| Very High | 97,008 – 8,706,582 | 79,139 | 14.88 |

### Key insights
- **Clear downward trend:** default rate falls at every step as income rises, from 24.41% (Very Low) to 14.88% (Very High).
- **Size of the gap:** the lowest-income group defaults about 9.5 percentage points more often than the highest, roughly 1.6 times the rate.
- **Statistically significant:** a chi-square test gives p < 0.001, so the pattern is very unlikely to be chance. With about 396,000 loans, though, almost any gap would be significant, so the size of the gap matters more.
- **Where the risk sits:** the bottom two bands (income under $55,500) are 40% of loans but about 47% of defaults.
- **Even the best band is not safe:** the Very High group still defaults at 14.88%, so high income does not remove risk.

### Business recommendation
Income is a useful risk signal and should stay in the model. Lower-income applicants may need closer review, such as stronger income verification or smaller loan limits. Income should not be used alone, because even the highest band defaults at nearly 15%.

## Analysis 3 — How does loan size relate to default?

### Business question
Do larger loans have higher default rates?

### Method
Split loans into five groups by loan amount (quintiles) and compared the default rate in each.

### Results

| Loan Size Group | Amount Range ($) | Loans | Default Rate (%) |
|---|---|---|---|
| Very Small | 500 – 6,625 | 79,414 | 16.20 |
| Small | 6,650 – 10,000 | 84,923 | 17.41 |
| Medium | 10,025 – 15,000 | 87,173 | 19.90 |
| Large | 15,025 – 20,500 | 65,585 | 22.38 |
| Very Large | 20,525 – 40,000 | 78,935 | 22.80 |

### Key insights
- **Clear upward trend:** default rate rises with loan size, from 16.20% (Very Small) to 22.80% (Very Large).
- **Size of the gap:** the largest loans default about 6.6 percentage points more often than the smallest, roughly 1.4 times the rate.
- **Biggest jumps happen in the middle:** the rate climbs about 2.5 points from Small to Medium and again from Medium to Large, then levels off (only +0.4 points) between Large and Very Large. Risk rises quickly up to about $20,000 and then flattens.
- **Where the losses sit:** loans above $15,000 are about 36% of the portfolio but about 42% of all defaults.
- **Statistically significant:** p < 0.001. With about 396,000 loans almost any gap would be significant
### Business recommendation
Loan size is a useful risk signal. Loans above about $15,000 may warrant tighter limits, stronger income checks, or higher pricing. Since the rate flattens above about $20,000, raising limits beyond that adds little extra risk per loan, but those loans are still the riskiest band.

## Analysis 4 — Does loan burden matter more than loan amount?

### Business question
Does the proportion of a borrower's income committed to a loan provide a stronger signal than the absolute loan amount?

### Method
Created `loan_to_income` (loan amount ÷ annual income), grouped it into five equal-sized bands (quintiles, about 79,000 loans each), and compared default rates. Also compared the single-variable ROC-AUC of `loan_to_income` with that of `loan_amnt`.

### Results

| Burden Group | Loan-to-Income Range | Loans | Default Rate (%) |
|---|---|---|---|
| Very Low | 0.0003 – 0.111 | 80,115 | 13.16 |
| Low | 0.111 – 0.170 | 78,297 | 15.00 |
| Medium | 0.170 – 0.232 | 79,295 | 17.81 |
| High | 0.232 – 0.313 | 79,135 | 22.57 |
| Very High | 0.313 – 40.0 | 79,187 | 29.54 |

| Variable | ROC-AUC |
|---|---|
| loan_amnt | 0.546 |
| loan_to_income | 0.607 |

### Key insights
- **Strong upward trend:** default rate rises at every step, from 13.16% (Very Low) to 29.54% (Very High).
- **Much bigger gap than loan size:** the Very High group defaults 16.4 percentage points above the Very Low group, about 2.2 times the rate. The same comparison for loan amount was 6.6 points (16.20% to 22.80%).
- **Risk accelerates:** each step up adds more than the last (+1.8, +2.8, +4.8, +7.0 points). Borrowers committing more than about 31% of their annual income to one loan are the danger zone.
- **Where the losses sit:** the top two bands (loan above about 23% of income) are 40% of loans but about 53% of all defaults.
- **Stronger signal:** `loan_to_income` has a higher AUC than `loan_amnt` (0.607 vs 0.546), so it separates defaulters from non-defaulters better. Loan amount is close to the 0.5 no-signal line
- **Both are modest alone:** an AUC of 0.607 is useful but not strong, so burden should be one input among several.

### Business recommendation
Affordability matters more than loan size. Instead of capping loans by dollar amount, cap them by share of income. For example flagging or repricing loans above roughly 30% of annual income.

## Analysis 5 — Does credit history matter?

### Business question
Are borrowers with shorter credit histories more likely to default?

### Method
Calculated credit history length (years between `earliest_cr_line` and `issue_d`), grouped it into five equal-sized bands (quintiles, about 79,000 loans each), and compared default rates. A chi-square test checked significance, and ROC-AUC measured signal strength.

### Results

| History Group | Years | Loans | Default Rate (%) |
|---|---|---|---|
| Very Short | 3.0 – 10.1 | 79,268 | 21.54 |
| Short | 10.2 – 13.0 | 80,412 | 20.48 |
| Medium | 13.0 – 16.0 | 79,009 | 19.53 |
| Long | 16.1 – 20.8 | 78,329 | 18.60 |
| Very Long | 20.8 – 70.2 | 79,012 | 17.88 |

### Key insights
- **Steady downward trend:** default rate falls at every step as history gets longer, from 21.54% (Very Short) to 17.88% (Very Long).
- **Modest gap:** the shortest-history borrowers default 3.7 percentage points more often than the longest, about 1.2 times the rate. That is much smaller than the gaps for loan burden (16.4 points) and income (9.5 points).
- **Gradual, not sudden:** each step lowers the rate by about 1 point, with no clear danger zone.
- **Statistically significant:** p < 0.001 (p = 2.95e-91). With about 396,000 loans
- **Weak signal alone:** the AUC is 0.476, below 0.5 because longer history means lower default. Its strength is its distance from 0.5, which is 0.024 (equivalent to an AUC of 0.524). That is weaker than loan amount (0.046) and loan-to-income (0.107).

### Business recommendation
Credit history length is a useful but minor risk signal. It should not drive approval decisions on its own. Affordability measures such as loan-to-income are far more informative. Borrowers with shorter histories could be reviewed slightly more closely, but the difference in risk is too small to justify strict rules.

## Analysis 6 — Default risk by loan grade

### Business question
Does LendingClub's own loan grade rank borrowers by actual default risk?

### Method
Grouped loans by `grade` (A to G) and calculated the default rate and share of loans for each grade. Measured signal strength with ROC-AUC, treating grades as an ordered scale (A = 1 to G = 7).

### Results

| Grade | Loans | Share of Loans (%) | Default Rate (%) |
|---|---|---|---|
| A | 64,187 | 16.2 | 6.29 |
| B | 116,018 | 29.3 | 12.57 |
| C | 105,987 | 26.8 | 21.18 |
| D | 63,524 | 16.0 | 28.87 |
| E | 31,488 | 8.0 | 37.36 |
| F | 11,772 | 3.0 | 42.79 |
| G | 3,054 | 0.8 | 47.84 |

### Key insights
- **Perfect ranking:** default rate rises at every grade, from 6.29% (A) to 47.84% (G). No grade is out of order.
- **Very wide spread:** Grade G borrowers default about 7.6 times as often as Grade A, a gap of roughly 41.5 percentage points. Every other variable in this report had a gap of 16 points or less.
- **Steady climb:** the rate rises by 5 to 9 points per grade, so there is no single cliff. Risk increases gradually across the whole scale.
- **Break-even point:** grades A and B (45.5% of loans) sit below the overall average of 19.6%, and Grade C (21.18%) is the first above it.
- **Where the losses sit:** Grade C is the largest source of defaults, at roughly 29% of all defaults. Grades D to G are about 28% of loans but about 47% of defaults.
- **Strongest signal so far:** AUC of 0.679, well above loan-to-income (0.607), loan amount (0.546), and credit history (0.476 or 0.524 when flipped).

### Business recommendation
The grading system separates safe borrowers from risky ones effectively, which supports risk-based pricing: the interest rate should rise with each grade to cover the higher losses. Grade C deserves the closest attention, since it is the biggest source of defaults in absolute numbers. Grades E to G default at 37% to 48%, so pricing in those grades must be high enough to absorb losses, or they should be restricted.

## Analysis 7 — Correlation analysis

### Business question
How are the numerical variables related to each other and to default, and which features are redundant?

### Method
Calculated a Spearman correlation matrix for all numerical variables, then examined predictor-to-target correlations and highly correlated pairs (|r| > 0.7).



| Variable | Correlation with default |
|---|---|
| int_rate | 0.245 |
| loan_to_income | 0.148 |
| dti | 0.128 |
| annual_inc | -0.086 |
| revol_util | 0.081 |
| mort_acc | -0.080 |
| loan_amnt | 0.063 |
| installment | 0.049 |
| cred_hist_years | -0.033 |
| open_acc | 0.027 |
| total_acc | -0.021 |
| pub_rec | 0.019 |
| pub_rec_bankruptcies | 0.008 |
| revol_bal | 0.003 |

| Pair | Correlation |
|---|---|
| installment and loan_amnt | 0.968 |
| pub_rec_bankruptcies and pub_rec | 0.862 |

### Key insights
- **All relationships with default are weak:** the largest is `int_rate` at 0.245, and most variables are below 0.1. No single variable predicts default well alone, so a model has to combine many weak signals.
- **Interest rate is not a usable feature:** it is LendingClub's own pricing, set from its risk assessment
- **Best legitimate predictors:** `loan_to_income` (0.148) and `dti` (0.128) lead. Loan-to-income is more than twice as strong as raw loan amount (0.063), which agrees with the AUC comparison in Analysis 4.
- **Direction makes sense:** higher income (-0.086) and more mortgage accounts (-0.080) go with lower default, while higher revolving utilization (0.081) goes with higher default.
- **Loan amount and income:** correlation of 0.489, moderate. Higher earners borrow more, but the two are not redundant.
- **Loan amount and loan-to-income:** correlation of 0.625, fairly high but below the 0.7 threshold. The ratio is built from loan amount, but income pulls it away enough that it carries extra information.
- **Redundant features:** `installment` and `loan_amnt` (r = 0.968) are nearly identical, and `pub_rec_bankruptcies` and `pub_rec` (r = 0.862) largely overlap.
- **Near-zero variables:** `revol_bal` (0.003) and `pub_rec_bankruptcies` (0.008) have almost no monotonic relationship with default.

## Analysis 8 — Does loan term affect default risk?

### Business question
Do 60-month loans default more often than 36-month loans, and does term explain the loan size effect?

### Method
Compared default rates for 36 and 60 month loans, then repeated the loan size analysis within each term to separate the two effects.

### Results

| Term | Loans | Share of Loans (%) | Default Rate (%) |
|---|---|---|---|
| 36 months | 302,005 | 76.3 | 15.77 |
| 60 months | 94,025 | 23.7 | 31.94 |

Default rate by loan size within each term:

| Loan Size Group | 36 months (%) | 60 months (%) | Share of loans that are 60-month (%) |
|---|---|---|---|
| Very Small | 15.96 | 25.54 | 2.5 |
| Small | 16.63 | 29.44 | 6.1 |
| Medium | 15.44 | 32.14 | 26.7 |
| Large | 15.44 | 33.51 | 38.4 |
| Very Large | 14.59 | 31.46 | 48.7 |

### Key insights
- **Very large term gap:** 60-month loans default at 31.94%, versus 15.77% for 36-month loans. That is a gap of 16.2 percentage points, about twice the rate, and the largest gap of any single variable except grade.
- **Where the losses sit:** 60-month loans are only 23.7% of the portfolio but about 39% of all defaults.
- **Loan size is mostly a term effect among 36-month loans:** in Analysis 3, default rate rose with loan size, but within 36-month loans it is flat to slightly falling (15.96% down to 14.59%). The overall upward trend came from the mix of loans, not from loan size itself.
- **Why the overall trend appeared:** larger loans are far more likely to be 60-month loans (2.5% of Very Small loans versus 48.7% of Very Large). Larger loans looked riskier because they are more often long-term loans.
- **Some loan size effect remains within 60-month loans:** the rate rises from 25.54% to a peak of 33.51% (Large), about 8 points, then dips to 31.46% for Very Large loans.
- **Statistical significance:** [p < 0.001]. A gap this large on about 396,000 loans will be significant.

### Business recommendation
Term is a much stronger risk signal than loan amount. Pricing and limits should be set by term first: 60-month loans need higher interest rates, stricter approval criteria, or smaller limits to cover roughly double the default rate