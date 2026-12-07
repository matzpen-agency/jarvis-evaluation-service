# BIRD-Verified-CoT-2462 (bundled subset)

`bird_verified_cot_2462.jsonl` holds the 2,462 verified questions of the
**BIRD-Verified-CoT-2462 (GPT-5.4 distilled)** dataset, reduced to the fields
the evaluation uses: `question_id`, `db_id`, `question`, `evidence`, `SQL`,
`grading_method`.

It is bundled so evaluations run inside a private network with no internet
access.

- Source: https://huggingface.co/datasets/wenyupapa/BIRD-Verified-CoT-2462-GPT5.4
  (config `valid_only`)
- Built on the BIRD benchmark (https://bird-bench.github.io), arXiv:2305.03111
- License: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).
  This file is a derivative (fields removed, rows sorted by `db_id`,
  `question_id`) and is shared under the same license.

# BIRD Mini-Dev 2026 (Hebrew)

`bird_minidev_2026_he.jsonl` is what the studio's "Run Public Benchmark"
evaluates: the BIRD Mini-Dev 2026 questions over 11 databases (76 tables),
translated to Hebrew with corrected gold SQL. Fields: `question_id`, `db_id`,
`difficulty`, `question`, `evidence` (Hebrew), `question_en`, `evidence_en`,
`SQL`.

`SQL` is Trino on the databases loaded one schema each, `"bird_<db_id>"."<table>"`,
with clean column names. The file keeps only the questions whose gold SQL
returned BIRD's SQLite answer when run on the dev161 Trino catalog `bird`.

- Source: BIRD Mini-Dev (https://huggingface.co/datasets/birdsql/bird_mini_dev),
  2026 bundle `t2s_bird_minidev2026_trino_he`.
- Built on the BIRD benchmark (https://bird-bench.github.io), arXiv:2305.03111
- License: CC BY-SA 4.0, as the BIRD benchmark. This file is a derivative
  (translated, gold SQL rewritten for Trino) shared under the same license.
