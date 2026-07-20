# Benchmark: German ticket intent classification

> **ILLUSTRATIVE placeholders.** These accuracy/F1 numbers come from an offline deterministic stub, not a real GPU training run. Replace them by running the real pipeline (see README > Reproduction). The harness that produced this table is real.

| Condition | Accuracy | Macro-F1 | N |
|---|---|---|---|
| Base model, zero-shot prompt | 0.375 | 0.378 | 48 |
| Base model, few-shot prompt | 0.750 | 0.746 | 48 |
| LoRA fine-tuned (this project) | 0.875 | 0.876 | 48 |

## Cost & latency argument (illustrative estimates)

At **50,000 tickets/month**:

| Approach | Cost/month | Latency/ticket |
|---|---|---|
| Hosted API prompting | $75.00 | 900 ms |
| Local LoRA small model | $1.00 | 40 ms |

~**75x cheaper** and ~22x lower latency per ticket.
