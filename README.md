# Beyond the Firm: Post-Cutoff Out-of-Sample Tests

## Working Paper

The latest version of the working paper, *Beyond the Firm: The Information Ecosystem of the Corporation*, is available on [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7598660).

This repository contains the code for post-cutoff prediction in *Beyond the Firm: The Information Ecosystem of the Corporation*.
It asks whether disclosures by a firm's suppliers, customers, and competitors
help predict its profitability, volatility, and returns after the language
model's June 2024 knowledge cutoff.

## What we do

We compare two forecasting models. The first uses the firm's own disclosures
and the paper's controls. The second adds information from its suppliers,
customers, and competitors. Both models include the lagged outcome, firm size,
market-to-book ratio, book leverage, tangibility, firm age, and the
outcome-specific Macro score.

The language model assigns a score to each disclosure's implications for the
focal firm. We average the firm's own scores and weight ecosystem disclosure
scores by the assessed strength of the underlying business relationship.
For each forecast, we estimate regression coefficients from the previous
quarter's cross-section and apply them to the current quarter's predictors.
The text model remains fixed while the regression coefficients update each
quarter.

We measure predictive accuracy within each quarter's cross-section and then
average across quarters. The statistic of interest is the increase in
out-of-sample R-squared when ecosystem information is added:

$$
\Delta_E^{\mathrm{OOS}}
=R^{2,\mathrm{OOS}}_{\mathrm{focal+ecosystem}}
-R^{2,\mathrm{OOS}}_{\mathrm{focal}}.
$$

Thus, a value of 0.093 means that adding ecosystem information raises this
measure of predictive accuracy by 0.093, or 9.3 percentage points. It is not
the combined model's total R-squared.

## Current results reported in the paper

| Realized-outcome window | Quarters | ROA | Volatility | Return |
|---|---:|---:|---:|---:|
| 2024Q4 | 1 | 0.093 | 0.104 | 0.020 |
| 2025Q1-2026Q1 | 5 | 0.087 | 0.098 | 0.014 |

Source: *Information_Ecosystem (29).pdf*, Table 8, Panel B, printed page 57
(PDF page 58). Entries are the incremental ecosystem contribution defined
above. They are transcribed from the draft, not newly estimated for this
code release. The underlying firm-level data and historical model responses
are needed to reproduce them.

The reported contribution to profitability and volatility prediction is
similar across the two windows. The contribution to return prediction is
positive but smaller in the later window. The first row covers one quarter;
the second covers five. Comparisons of these short windows are descriptive.

Window labels refer to **realized outcomes**, as confirmed by the author.
For example, the 2024Q4 outcome is forecast using disclosures from 2024Q3.
The prior cross-sectional regression uses 2024Q2 predictors and 2024Q3
outcomes, subject to those outcomes actually being available when the
forecast is made.


## Prompts and reproducibility

The two prompts printed in Appendix B are included in [prompts/](prompts/):
the ecosystem impact-assessment prompt and the relation-strength prompt.
The scoring code saves the rendered requests, responses, model revision,
and inference settings so that each assessment can be inspected and reused.
The exact historical focal-disclosure and Macro prompts are not printed in
that appendix. The package therefore accepts the archived focal and Macro
scores; rescoring focal disclosures requires supplying the original focal
instructions.

Every forecast uses dated inputs. The code excludes training outcomes that
were not yet public at the forecast origin, and checks when disclosures,
relationships, and other predictors became available. This is especially
relevant for accounting outcomes, which can be released after quarter-end.
If the specified previous-quarter regression cannot be estimated with
available data, the run stops and identifies the problem.

This is a historical validation after the model's training cutoff. It does
not claim the model was deployed to make forecasts during 2024. The cutoff
and open-model documentation are available from
[OpenAI](https://developers.openai.com/api/docs/models/gpt-oss-20b).

## Running the code and adding new observations

To extend the results, append newly available data, add a completed outcome
window to `config.json`, and use the same model checkpoint and prompts.
Keep earlier run folders so changes in estimates can be traced to new data
or documented corrections. 
