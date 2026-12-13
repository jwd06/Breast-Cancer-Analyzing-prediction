# Test values for the web page

Type these into the form and press **Estimate risk**. Expected results come from `model.joblib` (decision threshold 0.156), so they change if you retrain the model.

Top contributions are SHAP values in log-odds: positive pushes the risk up, negative down.

## Summary

| # | Case | Probability | Flag |
|---|---|---|---|
| 1 | Defaults (page opens with these) | 3.3% | Not higher risk |
| 2 | Low risk: small tumour, hormone positive | 1.9% | Not higher risk |
| 3 | Middle: larger tumour, a few nodes | 13.5% | Not higher risk |
| 4 | High risk: grade 3, hormone negative, many nodes | 73.9% | Higher risk |
| 5 | Extreme high: maximum values | 76.5% | Higher risk |
| 6 | Extreme low: minimum values | 3.5% | Not higher risk |

## Inputs and expected output

### 1. Defaults (page opens with these)

- Age 54, Race White, Marital status Married, Grade 2
- Estrogen Positive, Progesterone Positive
- T stage T2, N stage N1, 6th stage IIA, A stage Regional
- Tumour size 30 mm, nodes examined 14, nodes positive 2
- **Expected:** 3.3%, Not higher risk
- Biggest bars: Age · 54 (-0.33), Nodes positive · 2 (-0.23), 6th stage · IIA (-0.16)

### 2. Low risk: small tumour, hormone positive

- Age 45, Race White, Marital status Married, Grade 1
- Estrogen Positive, Progesterone Positive
- T stage T1, N stage N1, 6th stage IIA, A stage Regional
- Tumour size 8 mm, nodes examined 20, nodes positive 1
- **Expected:** 1.9%, Not higher risk
- Biggest bars: Grade · 1 (-0.37), Nodes positive · 1 (-0.30), Tumour size · 8 mm (-0.25)

### 3. Middle: larger tumour, a few nodes

- Age 60, Race White, Marital status Married, Grade 3
- Estrogen Positive, Progesterone Positive
- T stage T2, N stage N2, 6th stage IIIA, A stage Regional
- Tumour size 40 mm, nodes examined 15, nodes positive 5
- **Expected:** 13.5%, Not higher risk
- Biggest bars: Grade · 3 (+0.39), Progesterone · positive (-0.16), Nodes examined · 15 (-0.14)

### 4. High risk: grade 3, hormone negative, many nodes

- Age 62, Race Black, Marital status Widowed, Grade 3
- Estrogen Negative, Progesterone Negative
- T stage T3, N stage N3, 6th stage IIIC, A stage Regional
- Tumour size 70 mm, nodes examined 25, nodes positive 18
- **Expected:** 73.9%, Higher risk
- Biggest bars: Nodes positive · 18 (+0.80), Estrogen · negative (+0.44), Progesterone · negative (+0.42)

### 5. Extreme high: maximum values

- Age 69, Race Black, Marital status Separated, Grade 4
- Estrogen Negative, Progesterone Negative
- T stage T4, N stage N3, 6th stage IIIC, A stage Distant
- Tumour size 140 mm, nodes examined 61, nodes positive 46
- **Expected:** 76.5%, Higher risk
- Biggest bars: Nodes positive · 46 (+0.78), Estrogen · negative (+0.43), Progesterone · negative (+0.41)

### 6. Extreme low: minimum values

- Age 30, Race White, Marital status Married, Grade 1
- Estrogen Positive, Progesterone Positive
- T stage T1, N stage N1, 6th stage IIA, A stage Regional
- Tumour size 1 mm, nodes examined 1, nodes positive 1
- **Expected:** 3.5%, Not higher risk
- Biggest bars: Nodes examined · 1 (+0.41), Grade · 1 (-0.37), Nodes positive · 1 (-0.31)

## Error check

- Nodes examined 5, nodes positive 10 (other values default): expect the error "Positive nodes (10) can't be more than nodes examined (5)" and no result.

## Notes

- Cases 5 and 6 are extreme inputs, not realistic patients. They check the page handles the limits.
- The stages are chosen by hand, so some combinations (for example T1 with IIIC) are unrealistic. The model still scores them.
