# Corrected vs original report: what changed

Both generated from the same saved confusion counts. Original: `reports/full` (kept unchanged). Corrected: `reports/full_corrected`. No model was retrained and no test data were re-evaluated.

| quantity | rows compared | rows changed | max abs change |
|---|---|---|---|
| macro_f1 | 384 | 0 | 0.0000 |
| accepted_macro_f1 | 384 | 0 | 0.0000 |
| coverage | 384 | 0 | 0.0000 |
| healthy_false_alarm_rate | 384 | 0 | 0.0000 |
| fault_recall | 384 | 0 | 0.0000 |
| bearing_balanced_recall | 384 | 0 | 0.0000 |
| variability: original 'fold SD' vs fold-seed unit SD (same quantity, renamed) | 384 | 0 | 0.0000 |
| variability: original 'fold SD' vs genuine between-fold SD | 384 | 354 | 0.0813 |

Rows (protocol, model, scenario) with a changed value of accepted macro-F1 or macro-F1:

none

Variability, clean / missing-sensor scenarios (original 'fold SD' -> genuine between-fold SD):

| protocol | model | scenario | original 'fold SD' | between-fold SD |
|---|---|---|---|---|
| A | cnn_cur | clean | 0.194 | 0.181 |
| A | cnn_cur | vib_missing | 0.194 | 0.181 |
| A | cnn_vib | clean | 0.134 | 0.131 |
| A | cnn_vib | cur_missing | 0.134 | 0.131 |
| A | experts_qgate | clean | 0.124 | 0.107 |
| A | experts_qgate | cur_missing | 0.134 | 0.131 |
| A | experts_qgate | vib_missing | 0.194 | 0.181 |
| A | fusion_masked | clean | 0.135 | 0.132 |
| A | fusion_masked | cur_missing | 0.164 | 0.175 |
| A | fusion_masked | vib_missing | 0.095 | 0.055 |
| A | fusion_std | clean | 0.124 | 0.107 |
| A | fusion_std | cur_missing | 0.150 | 0.145 |
| A | fusion_std | vib_missing | 0.146 | 0.148 |
| A | masked_qgate | clean | 0.135 | 0.132 |
| A | masked_qgate | cur_missing | 0.164 | 0.175 |
| A | masked_qgate | vib_missing | 0.095 | 0.055 |
| A | rf_both | clean | 0.232 | 0.254 |
| A | rf_both | cur_missing | 0.271 | 0.297 |
| A | rf_both | vib_missing | 0.149 | 0.163 |
| A | rf_cur | clean | 0.192 | 0.210 |
| A | rf_cur | vib_missing | 0.192 | 0.210 |
| A | rf_vib | clean | 0.288 | 0.315 |
| A | rf_vib | cur_missing | 0.288 | 0.315 |
| A | std_qgate | clean | 0.124 | 0.107 |
| A | std_qgate | cur_missing | 0.150 | 0.145 |
| A | std_qgate | vib_missing | 0.146 | 0.148 |
| A | sys_full | clean | 0.184 | 0.188 |
| A | sys_full | cur_missing | 0.157 | 0.163 |
| A | sys_full | vib_missing | 0.198 | 0.181 |
| A | sys_no_abstain | clean | 0.131 | 0.123 |
| A | sys_no_abstain | cur_missing | 0.135 | 0.135 |
| A | sys_no_abstain | vib_missing | 0.192 | 0.175 |
| B | cnn_cur | clean | 0.110 | 0.075 |
| B | cnn_cur | vib_missing | 0.110 | 0.075 |
| B | cnn_vib | clean | 0.160 | 0.141 |
| B | cnn_vib | cur_missing | 0.160 | 0.141 |
| B | experts_qgate | clean | 0.175 | 0.121 |
| B | experts_qgate | cur_missing | 0.173 | 0.159 |
| B | experts_qgate | vib_missing | 0.110 | 0.075 |
| B | fusion_masked | clean | 0.162 | 0.155 |
| B | fusion_masked | cur_missing | 0.147 | 0.145 |
| B | fusion_masked | vib_missing | 0.125 | 0.111 |
| B | fusion_std | clean | 0.169 | 0.114 |
| B | fusion_std | cur_missing | 0.148 | 0.139 |
| B | fusion_std | vib_missing | 0.145 | 0.126 |
| B | masked_qgate | clean | 0.185 | 0.184 |
| B | masked_qgate | cur_missing | 0.174 | 0.178 |
| B | masked_qgate | vib_missing | 0.125 | 0.111 |
| B | rf_both | clean | 0.179 | 0.196 |
| B | rf_both | cur_missing | 0.212 | 0.233 |
| B | rf_both | vib_missing | 0.113 | 0.124 |
| B | rf_cur | clean | 0.193 | 0.211 |
| B | rf_cur | vib_missing | 0.193 | 0.211 |
| B | rf_vib | clean | 0.222 | 0.243 |
| B | rf_vib | cur_missing | 0.222 | 0.243 |
| B | std_qgate | clean | 0.169 | 0.114 |
| B | std_qgate | cur_missing | 0.167 | 0.163 |
| B | std_qgate | vib_missing | 0.145 | 0.126 |
| B | sys_full | clean | 0.147 | 0.136 |
| B | sys_full | cur_missing | 0.140 | 0.137 |
| B | sys_full | vib_missing | 0.104 | 0.048 |
| B | sys_no_abstain | clean | 0.148 | 0.127 |
| B | sys_no_abstain | cur_missing | 0.179 | 0.159 |
| B | sys_no_abstain | vib_missing | 0.110 | 0.084 |
