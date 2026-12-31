# NL2SQL — Fine-Tuned Text-to-SQL

[![CI](https://github.com/jayahareeswarreddy/nl2sql/actions/workflows/ci.yml/badge.svg)](https://github.com/jayahareeswarreddy/nl2sql/actions/workflows/ci.yml)

Fine-tuning **Qwen2.5-Coder-1.5B** with **QLoRA** to turn an English question
plus a table schema into a SQL query. Trained on a single free T4 GPU.

**Result:** SQL execution accuracy rose from **66.7% to 71.5%** and exact-match
from **23.5% to 31.0%** over the base model, from one run of about 30 minutes.

**Links:** [Live demo (Space)](https://huggingface.co/spaces/JayaHareeswarReddy/nl2sql) · [Model (adapter)](https://huggingface.co/JayaHareeswarReddy/nl2sql-qlora) · Dataset: [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)

*The demo Space sleeps after 48 hours without visitors. If you see "Starting", give it a minute or two; once awake it answers in a few seconds.*

## Results

Measured on a held-out test split (base model vs fine-tuned adapter), greedy decoding, one run.

| Model | Exact-match | Execution-match |
|-------|-------------|-----------------|
| Qwen2.5-Coder-1.5B (base)     | 23.5% | 66.7% |
| **+ QLoRA fine-tune (ours)**  | **31.0%** | **71.5%** |

Measured on 200 held-out test examples. Execution-match is scored only on the
165 whose gold query runs in SQLite; the other 35 are excluded. QLoRA fine-tuning
improved exact-match by **+7.5 points (~32% relative)** and execution accuracy
by **+4.8 points** — from a single ~30-minute run on a free T4 GPU.

## Approach

- **Method:** QLoRA (4-bit base weights + trainable LoRA adapters) via
  [Unsloth](https://github.com/unslothai/unsloth) + TRL `SFTTrainer`.
- **Data:** `gretelai/synthetic_text_to_sql` — each row has a schema
  (`sql_context`), a question (`sql_prompt`), and gold SQL (`sql`).
- **Prompt:** system instruction + schema + question → SQL completion.
- **Eval:** exact-match (normalized string) and execution-match (run both
  queries against an in-memory SQLite DB and compare result sets).

## Example outputs

Four of the first twelve rows of the evaluation split (seed 3407), run through the
[live Space](https://huggingface.co/spaces/JayaHareeswarReddy/nl2sql). They were picked to show
different outcomes, so they are not a random sample. Across all twelve, the model matched the gold
query's result on 4 of the 7 whose gold query runs in SQLite.

| Question | Generated SQL | Gold SQL | Result |
|---|---|---|---|
| What's the total number of properties in each city with inclusive housing policies? | `SELECT city, COUNT(*) FROM properties WHERE inclusive_policy = true GROUP BY city;` | identical | Exact match |
| What is the total number of financial transactions made by volunteers? | `SELECT COUNT(*) FROM FinancialTransactions;` | `SELECT COUNT(*) as TotalTransactions FROM FinancialTransactions INNER JOIN Volunteers ON FinancialTransactions.VolunteerID = Volunteers.VolunteerID;` | Execution match, but the model skipped the join. It passes only because every transaction in this sample data has a volunteer. |
| Count the number of suppliers from the United States. | `SELECT COUNT(*) FROM suppliers WHERE location = 'United States';` | `SELECT COUNT(*) FROM suppliers WHERE location = 'California';` | Miss. The question and the data disagree, since the only row is in California. |
| What is the change in co-ownership cost per property between consecutive rows, ordered by the 'co_ownership' table's ID? | `SELECT id, co_ownership_cost - LAG(co_ownership_cost) OVER (ORDER BY id) as co_ownership_cost_change FROM co_ownership;` | Uses `LAG(...) OVER (PARTITION BY city ORDER BY id)` and returns more columns | Miss. It chose a plausible window function but ignored the per-city partition and the extra output columns. |

The second row is why execution-match can overstate quality on small sample data, which is covered in the limitations below.

## Reproduce

### 1. Train (free GPU)
Open `train.py` in Google Colab (`Runtime > Change runtime type > T4 GPU`) or
Kaggle. Install deps and run:

```bash
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install --no-deps trl peft accelerate bitsandbytes datasets
```

Set `HF_TOKEN` (a write token) and `HF_USERNAME` at the top of `train.py`, then
run it. Training takes roughly 30–90 minutes depending on the GPU you get
(my run took about 30) and pushes the adapter to your HF Hub repo.

### 2. Evaluate
```bash
pip install transformers peft accelerate datasets torch
python eval.py --adapter JayaHareeswarReddy/nl2sql-qlora --n 200
```
It prints exact-match and execution-match for the base model and the adapter.
Unit tests for the scoring logic run with `pytest tests/`.

### 3. Deploy the demo
The `space/` folder is a ready Hugging Face Space (Gradio). Create a new Space,
upload `space/app.py`, `space/requirements.txt`, and `space/README.md`, and set
`ADAPTER_REPO` in `app.py` to your model repo.

## Limitations

- Trained and tested on synthetic data (`gretelai/synthetic_text_to_sql`), so
  scores will differ on real-world schemas.
- Best on single-table and simple multi-column queries; JOIN-heavy queries
  are out of scope.
- The test set is small (200 examples, 165 executable) and results come from a
  single run, so treat differences of a few points as indicative, not exact.
- Execution-match runs on the few sample rows in each schema, so a query that
  skips a join or a filter can still match by luck (see the second example above).
- Exact-match compares normalised SQL strings, so equivalent queries written
  differently count as misses. Execution-match is the fairer number.
- Not for production use against live databases without validation.

## Repo layout
```
train.py            # QLoRA training (Colab/Kaggle)
eval.py             # base vs fine-tuned evaluation
space/app.py        # Gradio demo
space/requirements.txt
space/README.md     # Space config + card
tests/              # scoring-logic tests (run in CI)
```

## License
Apache-2.0 (matches the base model).
