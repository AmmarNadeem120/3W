# 3W Benchmark 2 Data Audit

## Eligibility

- Candidate real instances: 52
- Eligible instances: 36
- Ineligible instances: 16
- Unique eligible wells: 15
- Observations in eligible instances: 819,990

## Eligible Instances by Event

| Event code | Instances |
|---:|---:|
| 1 | 3 |
| 2 | 16 |
| 5 | 8 |
| 6 | 4 |
| 7 | 3 |
| 8 | 2 |

## Eligible Instances by Well

| Well | Instances |
|---|---:|
| WELL-00001 | 1 |
| WELL-00002 | 4 |
| WELL-00003 | 2 |
| WELL-00004 | 1 |
| WELL-00006 | 5 |
| WELL-00009 | 1 |
| WELL-00010 | 1 |
| WELL-00011 | 9 |
| WELL-00012 | 1 |
| WELL-00013 | 1 |
| WELL-00015 | 2 |
| WELL-00016 | 1 |
| WELL-00017 | 5 |
| WELL-00019 | 1 |
| WELL-00021 | 1 |

## Sensor Quality on Eligible Normal Periods

| Sensor | Missing fraction | All-missing instances | Low-variance instances | Normal mean range | Normal scale range |
|---|---:|---:|---:|---:|---:|
| P-PDG | 0.0038 | 0 | 18 | [-1.18e+42, 3.078e+09] | [0, 3.095e+26] |
| P-TPT | 0.0038 | 0 | 4 | [0, 2.942e+09] | [0, 9.771e+06] |
| T-TPT | 0.0038 | 0 | 9 | [0, 119.2] | [0, 2.237] |
| P-MON-CKP | 0.1955 | 10 | 0 | [-7985, 1.207e+07] | [27.83, 4.572e+05] |
| T-JUS-CKP | 0.2866 | 15 | 1 | [32.3, 173.1] | [5.684e-14, 1.227] |
| P-JUS-CKGL | 0.2655 | 15 | 0 | [1.294e+06, 1.775e+09] | [75.56, 9.695e+06] |
| T-JUS-CKGL | 1.0000 | 36 | 0 | N/A | N/A |
| QGL | 0.2515 | 14 | 18 | [0, 1.239] | [0, 0.478] |

The audit describes the data; it does not by itself establish that a preprocessing choice improves a model. Claim 5 requires a controlled downstream impact comparison.
