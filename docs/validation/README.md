# Hand validation of the exposure tiers

AGENTS.md, Phase 1 step 6: two people label a random sample of about 100 items per tier, independently, and we
report precision per tier. The sheets were drawn with a fixed seed (20261202) from the study passages of both
splits by `PYTHONPATH=src python -m exposure.validation_sheet`; rerunning it writes the same rows.

## The two sheets

**`confirmed_sheet.csv`** (100 passages the study treats as read). Each row shows the end of the LAMBADA passage
and the training text Pythia actually read at that passage's first verified copy, decoded from the exact tokens
at that training position. Label `yes` if the training text contains this passage *including its final answer
word*, `no` if it does not, `unsure` otherwise.

**`clean_sheet.csv`** (100 passages the study treats as never read). Each row shows the passage and the counts
our exact search found for three 13- and 8-word windows. Search the Pile yourself in the infini-gram web
interface (index `v4_piletrain_llama`) for two shorter phrases of your choosing, not the windows already
searched, and write them in `phrases_searched`. Label `yes` if the passage with its answer is in the Pile, `no`
if you find no copy, `unsure` otherwise.

## Rules

- Label alone. Person A fills `label_A`, person B fills `label_B`; do not look at the other column first.
- Use only `yes`, `no` or `unsure`; put anything else in `note`.
- Do not change any other column.

## Scoring

`PYTHONPATH=src python -m exposure.validation_sheet --score` writes `precision.json`: per tier, the share of rows
both people label correct (`yes` for confirmed, `no` for clean) with a 95% Wilson interval, and Cohen's kappa.
The precision of the clean tier is the hand check on missed exposure, which the paper otherwise bounds with the
automated audit (Section 7). Report both, whatever they show.
