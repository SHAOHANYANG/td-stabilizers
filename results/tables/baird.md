| Model | Loss | lr=0.001 | lr=0.01 | lr=0.03 | lr=0.1 |
|---|---|---|---|---|---|
| Linear | MSE | inf (17 div.) | diverged | diverged | diverged |
| Linear | MSE (tanh-bounded) | 9.8 | 9.9 | 10 | 25 |
| Linear | Two-Hot | 9.3 | 0.3 | 0.29 | 0.29 |
| Linear | HL-Gauss | 11 | 1.7 | 0.36 | 0.033 |
| MLP, no norm | MSE | diverged | diverged | diverged | diverged |
| MLP, no norm | MSE (tanh-bounded) | 2.4e-05 | 0.00085 | 10 | 25 |
| MLP, no norm | Two-Hot | 3.3 | 0.17 | 0.05 | 0.022 |
| MLP, no norm | HL-Gauss | 3.6 | 0.033 | 0.02 | 0.0057 |
| MLP, LayerNorm | MSE | 0.00088 | 4.1e-05 | 2.9e-06 | 3.6e-07 |
| MLP, LayerNorm | MSE (tanh-bounded) | 4.9e-05 | 10 | 25 | 40 |
| MLP, LayerNorm | Two-Hot | 5.5 | 0.29 | 0.035 | 0.007 |
| MLP, LayerNorm | HL-Gauss | 7.3 | 0.56 | 0.13 | 0.037 |
