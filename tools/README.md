# Evaluating Dream recall

Run these developer tools from the repository root. The lexical comparison uses the standard library and makes no model calls. Chunk vector experiments use local ONNX models or your own embedding server. Only the optional Codex probes use live model sessions.

## Freeze the inputs

Use a new private directory outside the repository. Keep the corpus, questions, rendered passages and review sheets local. Stop if Dream is paused. The snapshot reads the configured database with Dream's read-only connection and applies retention to the recall index. It does not collect raw transcripts, change calibration or rebuild the live index.

```bash
umask 077
out=$(mktemp -d)
history="$HOME/.config/dream/eval/private.json"
bench=tools/recall_benchmark.py
PYTHONPATH=dream python "$bench" snapshot --fixture "$history" --output "$out/snapshot.json"
```

The calibration fingerprint must match the historical fixture. Prepare a private `$out/questions.json` before inspecting results. Each item needs a unique ID, a Polish question, matching Polish and English queries (3–8 words each), expected source IDs and required evidence. Optional fields are `category`, `cwd`, `project` and `forbidden` (source IDs that disqualify an answer). Use target IDs from the snapshot outside `excluded_targets`. The IDs below are illustrative.

```json
{"cases": [
  {"id":"p1","question":"Kiedy można usunąć kopię Atlas?",
   "pl":"Atlas usunięcie kopii","en":"Atlas backup deletion","category":"decision",
   "relevant":["example-id"],"required":[["two","2"],["successful restores","udanych odtworzeniach"]]},
  {"id":"n1","question":"Kto prowadzi projekt Zeta?",
   "pl":"Zeta osoba odpowiedzialna","en":"Zeta project owner","category":"negative",
   "relevant":[],"required":[]}
]}
```

Avoid reusing calibration targets or multiple questions about one fact. Verify that negative cases really have no answer, including some with vocabulary shared by existing projects. Keep the same working directory and project hint across each pair. The benchmark checks source evidence and IDs, but cannot establish whether a question is well phrased or genuinely unanswerable.

## Run both revisions

Use a trusted local baseline. The example uses the parent of the rendering change. Set `PYTHONPATH` to choose which revision supplies Dream's retrieval and rendering functions. Run the same script and inputs for both. Outputs must be new paths.

```bash
mkdir "$out/baseline"
git archive 7422b84 dream VERSION | tar -xf - -C "$out/baseline"
for version in old new; do
  runtime=dream
  if test "$version" = old; then runtime="$out/baseline/dream"; fi
  PYTHONPATH="$runtime" python "$bench" regression --fixture "$history" --output "$out/reg-$version.json"
  PYTHONPATH="$runtime" python "$bench" replay --fixture "$out/snapshot.json" \
    --cases "$out/questions.json" --output "$out/$version.json"
done
PYTHONPATH=dream python "$bench" regression-diff --old "$out/reg-old.json" --new "$out/reg-new.json" \
  --output "$out/reg-diff.json"
for action in blind report; do
  PYTHONPATH=dream python "$bench" "$action" --old "$out/old.json" --new "$out/new.json" \
    --cases "$out/questions.json" --output "$out/$action.json"
done
```

Regression uses the same uncalibrated lexical pipeline as the fixture evaluator. It removes now-excluded documents and their questions before loading the in-memory database and reports the omitted counts. Replay uses the snapshot threshold, five agent candidates, 4,000 code points, and no adapters or usage boost. It also measures the prompt retrieval path on the original Polish question without previous session exclusions, character text, or hook startup. Timing excludes the separate diagnostic ranking pass.

| Result | Renderer | Query |
| --- | --- | --- |
| A | old | Polish |
| B | new | Polish |
| C | old | English |
| D | new | English |

The comparison checks identical selection order for a given language. `BD` measures English versus Polish after the rendering change. `AB` and `CD` isolate the renderer. The confidence interval uses 10,000 paired bootstrap resamples of answerable questions. It describes variation in this sample only.

Each required group needs one matching phrase, ignoring case and whitespace. All groups must occur in a single delivered passage. Alternative sources can count. A flagged forbidden source invalidates the hit. Questions with no expected source pass only if the result is empty. The heuristic cannot judge negation or every paraphrase. Inspect `blind.json` for ambiguous cases. It shuffles distinct question and text combinations and hides the variants, search queries and provenance IDs. Set only `verdict` to true or false on reviewed entries, retaining null elsewhere. Run `report` again with `--reviews "$out/blind.json"` and a fresh output path. Never use these cases to fit a threshold.

## Optional agent probes

Each invocation below starts one fresh, ephemeral, read-only Codex session with a synthetic store and the recall section of the skill. Set `MODEL` to the authorized Codex model. These sessions consume the Codex subscription. Run only when requested. A failed setup is an invalid trial. Inspect the first query, the preserved identifier, the reply language and correctness separately.

```bash
for index in 0 1 2 3 4 5; do
  for channel in mcp cli; do
    python tools/recall_probes.py --model "$MODEL" --channel "$channel" --index "$index" \
      --output "$out/probe-$channel-$index.json"
  done
done
```

The probe supplies the skill text and selects the channel explicitly. It tests following the instruction after loading it. It does not test skill discovery. Unit tests use fake Codex responses and a local synthetic database.

```bash
pytest -q -p no:cacheprovider dream/test_recall_benchmark.py
```

## Local chunk experiment

Keep one read-only source snapshot with its original lexical calibration.
The development set, calibration set and test set must use disjoint fact
families. Remove prior targets, alternate revisions and duplicates from
target selection. Keep the remaining eligible documents as distractors.
Reserve whole projects where possible. Manually check the evidence and the
absence of an answer for negative questions. Never commit the private files.

Use a separate configuration file in the private directory with a fresh
absolute `[storage].db_path`, the same retention settings and memory root,
`[recall.hybrid]` as described in the README and an absolute
`calibration_path` pointing to the eventual thresholds file. Leave the
document embedder off unless `encoder = "server"` uses it. Run these commands from a checkout with the optional
dependencies installed. The build refuses an existing database or the
default database path. It copies only eligible snapshot documents.

Prepare two files using the `cases` format above. Save the calibration
cases as `calibration.json` and the separate test set as `test.json`.
For a blind review, add an `answer` in plain language. Group related test
cases with the same `fact_group` within each category. Use `conflict`,
`multi`, `identifier` and `long` for the corresponding categories. Freeze
the inputs before development, keep the answer key away from tuning and
record code and model digests before opening it.

```bash
export PYTHONPATH="$PWD/dream:$PWD/tools"
export out
python - <<'PY'
import os
from pathlib import Path
from recall_benchmark import digest, read, save, validate_cases
from pause_control import is_paused
if is_paused():
    raise SystemExit("Dream paused")
p = Path(os.environ["out"])
corpus = read(p/"snapshot.json")
cal = read(p/"calibration.json")["cases"]
test = read(p/"test.json")["cases"]
for rows in (cal, test):
    validate_cases(corpus, rows)
def targets(rows):
    return {i for row in rows for i in row["relevant"]}
if targets(cal) & targets(test):
    raise SystemExit("shared targets")
fields = {"question", "pl", "en", "project", "cwd"}
queries = [{k: v for k,v in c.items() if k in fields or k == "id"} for c in test]
key = [{k: v for k,v in c.items() if k not in fields} for c in test]
save(p/"queries.json", queries)
save(p/"key.json", key)
save(p/"lock.json", dict(corpus=digest(corpus), inputs=digest(queries),
                         key=digest(key), calibration=digest(cal), budget=4000))
PY

experiment=(python tools/hybrid_benchmark.py)
common=(--config "$out/private.toml" --corpus "$out/snapshot.json")
"${experiment[@]}" build "${common[@]}"
"${experiment[@]}" calibrate "${common[@]}" --cases "$out/calibration.json" \
    --lock "$out/lock.json" --output "$out/thresholds.json"
```

The cutoff limits false results on calibration negatives. For hybrid and
rerank modes the limit is 10% for full prompts and 12.5% for agent queries.
These leave headroom for harder unseen questions. BM25 and dense controls
use 20%. The agent route pools Polish and English keyword forms. The hook
uses full Polish questions. Keep the configured budget equal to the frozen
budget. Report observed rates on the test set separately. The calibration
limit does not guarantee a test error rate.
Choose the primary comparison on development data. Only then replay each
mode once. The D command below uses plain chunk BM25. For the historical
B-controlled ablation, reproduce B's lexical preprocessing and identifier
penalty separately and calibrate that control independently. Never use a
control threshold for production BM25.

```bash
for variant in D E F G; do
  "${experiment[@]}" "$variant" "${common[@]}" --cases "$out/queries.json" \
    --key "$out/key.json" --lock "$out/lock.json" --output "$out/$variant.json"
done
```

For A, B and C use `recall_benchmark.py replay` with the respective trusted
revisions, the same snapshot and the original `test.json`. Use the same
case fields so all question digests match. The local report API validates
these digests and case coverage. Set `primary` before the final test.

```python
from hybrid_report import report, review_sheet
from recall_benchmark import read, save
runs = {v: read(p / f"{v}.json") for v in "ABCDEFG"}
cases = read(p / "test.json")["cases"]
save(p / "blind.json", review_sheet(runs, cases, primary=primary))
save(p / "scores.json", report(runs, cases, primary=primary, holdout=reserved_ids))
```

Review question and passage pairs without provenance or variant names.
Change only `verdict` and pass the sheet to `report(..., reviews=sheet)`.
Keep the first scores too. Check the original sources for conflicting or
outdated claims. Report any fallback and measure cold start separately
from a warm process. A benchmark hit requires complete evidence in the
final rendered context. It does not measure a downstream generated answer.
