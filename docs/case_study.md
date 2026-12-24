# Case study: when does routing to a small model pay off?

## Summary

On these tasks, saving on model calls is rarely worth the errors. Moving all traffic from the frontier tier to the small model saves $1.47 per 1,000 requests and adds 575 failures. The saving disappears once a wrong answer costs more than **$0.0025**. Routing is still useful for narrow, low-risk request types, if the router is trained on real traffic.

The small model is measured. The frontier tier is an assumed ceiling that passes every task, so the break-even figure is a lower bound until a live frontier run replaces it.

## Where this sits in the AI value chain

Model providers set the price per token. The application team controls the layer above: which request goes to which model, and how errors are caught. The business result is not cost per token but total cost: `model cost + error rate x cost of an error`. The dashboard threshold is the control for that tradeoff.

## Results

| Traffic sent to small model | Random split | ML router | Cost per 1k (ML router) |
|---:|---:|---:|---:|
| 20% | 88.5% | 87.5% | $1.71 |
| 50% | 71.3% | 80.0% | $1.30 |
| 70% | 59.8% | 70.0% | $0.99 |

At 50% and 70% the router passes 9 to 10 points more tasks than a random split. At 20% it adds nothing, because some of its most confident picks are wrong. With 40 tasks, these gaps are indicative, not proven.

## Failure analysis: the jagged frontier

The small model passed 17 of 40 tasks: 6 of 10 in policy QA, 5 of 10 in extraction, 4 of 10 in SQL and analysis, and 2 of 10 in triage. Difficulty for a person did not predict difficulty for the model.

- **Hard but passed.** It joined three tables to compute revenue by category (SQL-04).
- **Easy but failed.** Asked how many customers are in Spain (SQL-01), it added an unneeded join to orders and silently dropped a customer with no orders. The query runs and looks plausible, which makes this the most dangerous kind of failure.
- **Locale.** It read the European amount 12.450,00 as 12.45 (EXT-04), an error of a factor of 1,000.
- **Tone over substance.** It rated an angry message about a moved button P1, and a politely worded data leak P4 (TRI-07, TRI-06).
- **Broken contracts.** It wrote `3200 * 0.95` with a comment inside JSON (EXT-07), so a parser rejects the whole answer.

## What the router taught me

The first version looked excellent: ROC AUC 0.92 in cross-validation. On the benchmark it scored 0.54, close to chance. The folds shared templates, so the classifier had learned to recognise templates instead of difficulty. I changed model selection to hold out whole templates, which picked Logistic Regression over Gradient Boosting. Its benchmark score is 0.69, but it scores only 0.38 on held-out training templates, so the signal is weak and uneven. I made this change after seeing the benchmark score, so a fresh test set is needed to confirm it.

## Recommendation

1. Default to the frontier tier. At $0.05 per error, the recommended threshold is 0.97, which sends only 4 of the 40 tasks to the small model.
2. Move one request type at a time, starting where outputs can be checked by code.
3. Add a validator before the router: failed JSON or SQL checks should trigger a retry on the frontier model.
4. Label a few hundred real requests and retrain before relying on router confidence.
