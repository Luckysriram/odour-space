# From a prediction flag to a reviewed correction

Use **Flag a wrong prediction** below a prediction to report that a descriptor’s probability seems too high or too low. A low-ranked descriptor can be selected even when it is absent from the chart. The probability concerns the presence of a descriptor, not perceived intensity.

## Submit a flag

Use the original input SMILES and the model name returned by `POST /predict`. This example assumes the default blend.

```bash
curl -i http://127.0.0.1:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"smiles":"COc1cc(C=O)ccc1O","model":"blend4-v1","label":"sweet","issue":"too_low"}'
```

The API returns HTTP 202 for a new flag or a repeat. Equivalent submissions for the same structure, model, API version, descriptor and direction share one row. Repeating a report cannot reopen a decision or add votes. Opposing reports remain separate.

| HTTP status | Meaning |
| --- | --- |
| 409 | The model name has changed. Predict again before submitting. |
| 422 | Check the structure, descriptor and fields. Only `too_high` and `too_low` are accepted. |
| 503 | Storage is unavailable or full. The operator should check permissions, available space and queue size. |

## Store and review privately

The Python default is `~/.odour-space/feedback.sqlite3`. Set `FEEDBACK_DB` to the same absolute file path for the server and reviewer to change it. Both Compose configurations mount a named volume at `/var/lib/odour-space`. For Compose deployments, run the commands inside the API container, for example `docker compose -f deploy/docker-compose.yml exec api python -m api.feedback list`.

The queue records the canonical structure including stereochemistry and fragments, the cleaned model input, model name, API version, descriptor, direction, UTC timestamps and review state. It stores no reporter identity, free-form public comments or client-supplied scores. Server access logs are separate. There is no public read or review endpoint.

Restrict database and backup access to reviewers. The queue holds 10,000 distinct reports including resolved rows. Before reaching capacity, stop writes, archive the database privately and configure a fresh file. Keep the archive identifier with any cited row ID. Follow the deployment’s retention policy. For public instances, apply request limits at the proxy. Submissions are unauthenticated and do not prove that a prediction was requested.

```bash
python -m api.feedback list
python -m api.feedback list --status verified
python -m api.feedback list --status dismissed
```

Inspect pending rows first. Check the exact compound, stereochemistry, concentration and descriptor definition against independent, permitted evidence. Missing catalogue annotations do not prove absence. Multiple users can disagree about the same smell. Leave unresolved cases pending. A poor probability estimate alone may warrant a calibration audit without a label change.

Use one of the following commands with a real pending ID and an evidence reference or dismissal reason. Decisions are final in the CLI. Keep private notes out of shared shell history.

```bash
python -m api.feedback review 12 verified --evidence "Panel record ID, protocol and descriptor finding"
python -m api.feedback review 13 dismissed --evidence "Reported compound differs from the measured isomer"
```

## Prepare a candidate retrain

1. **Curate the evidence.** For each verified case, independently extract the supported observation into a versioned correction table. Record the source, licence, structure, descriptor, measured outcome, reviewer and archive reference. Keep restrictions with the data. A direction flag alone never supplies a binary target.
2. **Protect evaluation data.** Match by model input and scaffold against the [frozen folds and reserves](README.md). Keep evaluation identities out of training for each fold. Quarantine corrections affecting held-out outcomes for a separate benchmark revision. Preserve the original scores and test labels.
3. **Build a separate dataset.** Apply reviewed observations only to eligible training rows. Resolve conflicting measurements and leave unknown labels masked. Record the dataset checksum, change log and split manifests. Neither the serving code nor training scripts import the queue as labels.
4. **Compare candidates.** Rerun the [training and evaluation workflow](../../README.md#reproduce-the-research) on the versioned inputs. Fit blend weights and calibration on validation data only. Compare macro ROC-AUC, average precision, affected descriptors and calibration by novelty against the unchanged baseline on identical splits.
5. **Release deliberately.** Review regressions, version the approved weights and metadata, rebuild dependent assets and rerun `python -m pytest tests -q`. Check prediction parity across release formats. Retain the previous bundle for rollback. Marking a row verified never triggers these steps.
