# PhishBench-SLM results summary

Best model per family (chosen by validation F1): classical: Linear SVM, slm: DistilBERT

## test_id (augmented training)

| Model | Family | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|
| DistilBERT | slm | 0.995 ± 0.001 | 0.994 ± 0.001 | 0.995 ± 0.000 | 0.005 ± 0.001 | 1.000 ± 0.000 |
| Qwen2.5-0.5B (LoRA) | slm | 0.992 ± 0.000 | 0.995 ± 0.000 | 0.993 ± 0.000 | 0.008 ± 0.000 | 0.999 ± 0.000 |
| Linear SVM | classical | 0.989 ± 0.000 | 0.991 ± 0.000 | 0.990 ± 0.000 | 0.011 ± 0.000 | 0.999 ± 0.000 |
| Logistic Regression | classical | 0.989 ± 0.000 | 0.990 ± 0.000 | 0.989 ± 0.000 | 0.011 ± 0.000 | 0.999 ± 0.000 |
| XGBoost | classical | 0.985 ± 0.001 | 0.990 ± 0.000 | 0.987 ± 0.001 | 0.015 ± 0.001 | 0.999 ± 0.000 |
| Naive Bayes | classical | 0.986 ± 0.000 | 0.944 ± 0.000 | 0.964 ± 0.000 | 0.014 ± 0.000 | 0.996 ± 0.000 |

## test_llm (augmented training)

| Model | Family | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|
| Linear SVM | classical | 0.973 ± 0.000 | 0.979 ± 0.000 | 0.976 ± 0.000 | 0.025 ± 0.000 | 0.998 ± 0.000 |
| Qwen2.5-0.5B (LoRA) | slm | 0.978 ± 0.000 | 0.972 ± 0.000 | 0.975 ± 0.000 | 0.020 ± 0.000 | 0.997 ± 0.000 |
| Logistic Regression | classical | 0.968 ± 0.000 | 0.980 ± 0.000 | 0.974 ± 0.000 | 0.030 ± 0.000 | 0.998 ± 0.000 |
| DistilBERT | slm | 0.961 ± 0.006 | 0.985 ± 0.002 | 0.973 ± 0.003 | 0.036 ± 0.006 | 0.997 ± 0.000 |
| XGBoost | classical | 0.945 ± 0.003 | 0.979 ± 0.002 | 0.962 ± 0.002 | 0.052 ± 0.003 | 0.995 ± 0.000 |
| Naive Bayes | classical | 0.882 ± 0.000 | 0.990 ± 0.000 | 0.933 ± 0.000 | 0.121 ± 0.000 | 0.991 ± 0.000 |

## test_seed (augmented training)

| Model | Family | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (LoRA) | slm | 0.955 ± 0.000 | 0.982 ± 0.000 | 0.968 ± 0.000 | 0.043 ± 0.000 | 0.995 ± 0.000 |
| Linear SVM | classical | 0.954 ± 0.000 | 0.969 ± 0.000 | 0.961 ± 0.000 | 0.043 ± 0.000 | 0.993 ± 0.000 |
| Logistic Regression | classical | 0.952 ± 0.000 | 0.967 ± 0.000 | 0.959 ± 0.000 | 0.044 ± 0.000 | 0.991 ± 0.000 |
| DistilBERT | slm | 0.954 ± 0.007 | 0.949 ± 0.004 | 0.951 ± 0.004 | 0.042 ± 0.007 | 0.990 ± 0.001 |
| Naive Bayes | classical | 0.918 ± 0.000 | 0.945 ± 0.000 | 0.932 ± 0.000 | 0.076 ± 0.000 | 0.977 ± 0.000 |
| XGBoost | classical | 0.926 ± 0.003 | 0.922 ± 0.010 | 0.924 ± 0.006 | 0.067 ± 0.003 | 0.977 ± 0.001 |

## test_id (base training)

| Model | Family | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|
| DistilBERT | slm | 0.995 ± 0.001 | 0.995 ± 0.001 | 0.995 ± 0.001 | 0.005 ± 0.001 | 1.000 ± 0.000 |
| Qwen2.5-0.5B (LoRA) | slm | 0.992 ± 0.000 | 0.996 ± 0.001 | 0.994 ± 0.000 | 0.008 ± 0.000 | 1.000 ± 0.000 |
| Linear SVM | classical | 0.991 ± 0.000 | 0.991 ± 0.000 | 0.991 ± 0.000 | 0.009 ± 0.000 | 0.999 ± 0.000 |
| Logistic Regression | classical | 0.989 ± 0.000 | 0.991 ± 0.000 | 0.990 ± 0.000 | 0.011 ± 0.000 | 0.999 ± 0.000 |
| XGBoost | classical | 0.985 ± 0.001 | 0.991 ± 0.001 | 0.988 ± 0.001 | 0.015 ± 0.001 | 0.999 ± 0.000 |
| Naive Bayes | classical | 0.987 ± 0.000 | 0.944 ± 0.000 | 0.965 ± 0.000 | 0.012 ± 0.000 | 0.997 ± 0.000 |

## test_llm (base training)

| Model | Family | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|
| Linear SVM | classical | 0.893 ± 0.000 | 0.973 ± 0.000 | 0.931 ± 0.000 | 0.107 ± 0.000 | 0.981 ± 0.000 |
| Logistic Regression | classical | 0.879 ± 0.000 | 0.978 ± 0.000 | 0.926 ± 0.000 | 0.122 ± 0.000 | 0.981 ± 0.000 |
| Qwen2.5-0.5B (LoRA) | slm | 0.914 ± 0.015 | 0.886 ± 0.015 | 0.900 ± 0.009 | 0.076 ± 0.015 | 0.968 ± 0.006 |
| DistilBERT | slm | 0.892 ± 0.006 | 0.886 ± 0.052 | 0.888 ± 0.023 | 0.098 ± 0.012 | 0.963 ± 0.005 |
| Naive Bayes | classical | 0.874 ± 0.000 | 0.863 ± 0.000 | 0.868 ± 0.000 | 0.114 ± 0.000 | 0.939 ± 0.000 |
| XGBoost | classical | 0.766 ± 0.022 | 0.972 ± 0.004 | 0.857 ± 0.013 | 0.271 ± 0.035 | 0.954 ± 0.004 |

## test_seed (base training)

| Model | Family | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (LoRA) | slm | 0.936 ± 0.007 | 0.961 ± 0.021 | 0.948 ± 0.010 | 0.060 ± 0.007 | 0.990 ± 0.004 |
| Logistic Regression | classical | 0.934 ± 0.000 | 0.935 ± 0.000 | 0.935 ± 0.000 | 0.060 ± 0.000 | 0.983 ± 0.000 |
| Linear SVM | classical | 0.939 ± 0.000 | 0.928 ± 0.000 | 0.933 ± 0.000 | 0.055 ± 0.000 | 0.985 ± 0.000 |
| DistilBERT | slm | 0.923 ± 0.004 | 0.919 ± 0.020 | 0.921 ± 0.010 | 0.069 ± 0.005 | 0.977 ± 0.000 |
| XGBoost | classical | 0.909 ± 0.005 | 0.887 ± 0.012 | 0.898 ± 0.008 | 0.081 ± 0.004 | 0.967 ± 0.001 |
| Naive Bayes | classical | 0.921 ± 0.000 | 0.705 ± 0.000 | 0.799 ± 0.000 | 0.055 ± 0.000 | 0.951 ± 0.000 |

## Hypothesis tests

| H | Seed | Comparison | Test | Estimate [95% CI] | p (Holm) | Detail |
|---|---|---|---|---|---|---|
| H1 | 13 | distilbert vs svm | test_id | +0.0037 [+0.0022, +0.0052] | 1.113e-06 | McNemar b=130 c=60 (chi2_cc) |
| H1 | 42 | distilbert vs svm | test_id | +0.0047 [+0.0033, +0.0060] | 2.394e-10 | McNemar b=131 c=44 (chi2_cc) |
| H1 | 2027 | distilbert vs svm | test_id | +0.0033 [+0.0018, +0.0048] | 8.632e-06 | McNemar b=125 c=63 (chi2_cc) |
| H2 | 13 | distilbert vs svm | test_id -> test_llm | +0.0829 [+0.0713, +0.0942] |  | supported if the CI is entirely below 0 |
| H2 | 13 | distilbert vs svm | test_seed -> test_llm (matched) | +0.0742 [+0.0441, +0.1032] |  | same seed messages before/after LLM rewriting; supported if CI < 0 |
| H2 | 42 | distilbert vs svm | test_id -> test_llm | +0.1466 [+0.1336, +0.1596] |  | supported if the CI is entirely below 0 |
| H2 | 42 | distilbert vs svm | test_seed -> test_llm (matched) | +0.1127 [+0.0834, +0.1443] |  | same seed messages before/after LLM rewriting; supported if CI < 0 |
| H2 | 2027 | distilbert vs svm | test_id -> test_llm | +0.0423 [+0.0335, +0.0522] |  | supported if the CI is entirely below 0 |
| H2 | 2027 | distilbert vs svm | test_seed -> test_llm (matched) | +0.0487 [+0.0190, +0.0766] |  | same seed messages before/after LLM rewriting; supported if CI < 0 |
| H3 | 42 | distilbert vs svm | deepwordbug | +0.0817 | 0.001415 | z=3.192 |
| H3 | 42 | distilbert vs svm | pwws | -0.2811 | 2.098e-20 | z=-9.374 |
| H3 | 42 | distilbert vs svm | textbugger | -0.1681 | 9.403e-08 | z=-5.462 |
| H4 | 13 | distilbert: augmented vs base | test_llm | +0.0940 [+0.0834, +0.1051] | 1.019e-58 | FPR change on test_id legitimate = +0.0008 (limit +0.01); FPR change on LLM legitimate = -0.0638; McNemar on phishing only b=302 c=12 |
| H4 | 42 | distilbert: augmented vs base | test_llm | +0.1556 [+0.1422, +0.1686] | 2.058e-99 | FPR change on test_id legitimate = +0.0005 (limit +0.01); FPR change on LLM legitimate = -0.0420; McNemar on phishing only b=493 c=13 |
| H4 | 2027 | distilbert: augmented vs base | test_llm | +0.0490 [+0.0402, +0.0583] | 2.088e-25 | FPR change on test_id legitimate = -0.0016 (limit +0.01); FPR change on LLM legitimate = -0.0789; McNemar on phishing only b=175 c=24 |
| H4 | 13 | lr: augmented vs base | test_llm | +0.0026 [-0.0029, +0.0081] | 1 | FPR change on test_id legitimate = +0.0000 (limit +0.01); FPR change on LLM legitimate = -0.0925; McNemar on phishing only b=41 c=33 |
| H4 | 42 | lr: augmented vs base | test_llm | +0.0026 [-0.0030, +0.0080] | 1 | FPR change on test_id legitimate = +0.0000 (limit +0.01); FPR change on LLM legitimate = -0.0925; McNemar on phishing only b=41 c=33 |
| H4 | 2027 | lr: augmented vs base | test_llm | +0.0026 [-0.0029, +0.0084] | 1 | FPR change on test_id legitimate = +0.0000 (limit +0.01); FPR change on LLM legitimate = -0.0925; McNemar on phishing only b=41 c=33 |
| H4 | 13 | nb: augmented vs base | test_llm | +0.1271 [+0.1160, +0.1389] | 6.188e-84 | FPR change on test_id legitimate = +0.0013 (limit +0.01); FPR change on LLM legitimate = +0.0074; McNemar on phishing only b=396 c=4 |
| H4 | 42 | nb: augmented vs base | test_llm | +0.1271 [+0.1150, +0.1388] | 6.188e-84 | FPR change on test_id legitimate = +0.0013 (limit +0.01); FPR change on LLM legitimate = +0.0074; McNemar on phishing only b=396 c=4 |
| H4 | 2027 | nb: augmented vs base | test_llm | +0.1271 [+0.1159, +0.1395] | 6.188e-84 | FPR change on test_id legitimate = +0.0013 (limit +0.01); FPR change on LLM legitimate = +0.0074; McNemar on phishing only b=396 c=4 |
| H4 | 42 | qwen: augmented vs base | test_llm | +0.0759 [+0.0652, +0.0862] | 5.131e-41 | FPR change on test_id legitimate = +0.0000 (limit +0.01); FPR change on LLM legitimate = -0.0452; McNemar on phishing only b=264 c=30 |
| H4 | 13 | svm: augmented vs base | test_llm | +0.0062 [+0.0003, +0.0120] | 0.3185 | FPR change on test_id legitimate = +0.0014 (limit +0.01); FPR change on LLM legitimate = -0.0816; McNemar on phishing only b=50 c=31 |
| H4 | 42 | svm: augmented vs base | test_llm | +0.0062 [+0.0006, +0.0123] | 0.3185 | FPR change on test_id legitimate = +0.0014 (limit +0.01); FPR change on LLM legitimate = -0.0816; McNemar on phishing only b=50 c=31 |
| H4 | 2027 | svm: augmented vs base | test_llm | +0.0062 [+0.0006, +0.0118] | 0.3185 | FPR change on test_id legitimate = +0.0014 (limit +0.01); FPR change on LLM legitimate = -0.0816; McNemar on phishing only b=50 c=31 |
| H4 | 13 | xgb: augmented vs base | test_llm | +0.0081 [+0.0025, +0.0144] | 0.1269 | FPR change on test_id legitimate = +0.0000 (limit +0.01); FPR change on LLM legitimate = -0.1820; McNemar on phishing only b=62 c=37 |
| H4 | 42 | xgb: augmented vs base | test_llm | +0.0091 [+0.0023, +0.0164] | 0.0966 | FPR change on test_id legitimate = +0.0015 (limit +0.01); FPR change on LLM legitimate = -0.2216; McNemar on phishing only b=70 c=42 |
| H4 | 2027 | xgb: augmented vs base | test_llm | +0.0045 [-0.0013, +0.0107] | 0.7012 | FPR change on test_id legitimate = +0.0005 (limit +0.01); FPR change on LLM legitimate = -0.2544; McNemar on phishing only b=53 c=39 |

## Decisions

| H | Comparison | Test | Mean estimate | Decision |
|---|---|---|---|---|
| H1 | distilbert vs svm | test_id | +0.0039 | reject H0 |
| H2 | distilbert vs svm | test_id -> test_llm | +0.0906 | do not reject H0 |
| H2 | distilbert vs svm | test_seed -> test_llm (matched) | +0.0785 | do not reject H0 |
| H3 | distilbert vs svm | deepwordbug | +0.0817 | do not reject H0 |
| H3 | distilbert vs svm | pwws | -0.2811 | reject H0 |
| H3 | distilbert vs svm | textbugger | -0.1681 | reject H0 |
| H4 | distilbert: augmented vs base | test_llm | +0.0995 | reject H0 |
| H4 | lr: augmented vs base | test_llm | +0.0026 | do not reject H0 |
| H4 | nb: augmented vs base | test_llm | +0.1271 | reject H0 |
| H4 | qwen: augmented vs base | test_llm | +0.0759 | reject H0 |
| H4 | svm: augmented vs base | test_llm | +0.0062 | do not reject H0 |
| H4 | xgb: augmented vs base | test_llm | +0.0072 | do not reject H0 |
