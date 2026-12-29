# Trace a support message

Follow one message through the pipeline.

1. Check the category and required fields in [the schema](../src/setu/schema.py) and [taxonomy](../src/setu/taxonomy.py).
2. Inspect [the split](../src/setu/data/split.py) to confirm that examples from one template family stay together.
3. Compare the [rule baseline](../src/setu/evaluation/rule_baseline.py) with the model response. The [parser](../src/setu/evaluation/parser.py) checks both JSON syntax and field values.
4. Inspect [per-field metrics](../src/setu/evaluation/metrics.py). A valid record can still contain an incorrect category or unsupported entity.

[Training commands](training.md) · [Experiment protocol](EXPERIMENTS.md)
