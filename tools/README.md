# Evaluating Dream recall

Run these developer tools from the repository root. They use the standard library. The lexical comparison makes no model calls. Only the optional Codex probes use live model sessions.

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
