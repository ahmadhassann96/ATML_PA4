## p3_selection.json  (criterion: lowest dev perplexity (32 x 512 C4-train dev manifest), per target sparsity; selection time 554s)
| budget | candidate | dev PPL | calib block-error sum | selected |
|---|---|---|---|---|
| 0.5 | uniform_wanda | 17.092 | 0.1150 |  |
| 0.5 | owl_l0.04 | 16.830 | 0.0814 |  |
| 0.5 | owl_l0.08 | 16.787 | 0.0626 | yes |
| 0.5 | erreq_w1 | 72.007 | 0.3293 |  |
| 0.5 | erreq_wnumel | 66.016 | 0.4299 |  |
| 0.75 | uniform_wanda | 1277.190 | 1.7753 |  |
| 0.75 | owl_l0.04 | 630.285 | 1.0795 |  |
| 0.75 | owl_l0.08 | 272.105 | 0.5787 | yes |
| 0.75 | erreq_w1 | 1908.256 | 2.2336 |  |
| 0.75 | erreq_wnumel | 4180.714 | 3.2660 |  |

## q3_selection.json  (criterion: lowest dev perplexity (32 x 512 C4-train dev manifest), per budget; selection time 491s)
| budget | candidate | dev PPL | calib block-error sum | selected |
|---|---|---|---|---|
| int4 | uniform_awq | 13.143 | 0.0226 |  |
| int4 | knap_w1 | 14.863 | 0.0462 |  |
| int4 | knap_wnumel | 14.147 | 0.0298 | yes |
| int3 | uniform_awq | 16.861 | 0.1138 |  |
| int3 | knap_w1 | 21.657 | 0.2329 |  |
| int3 | knap_wnumel | 20.312 | 0.1675 | yes |
