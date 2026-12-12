# CashCatch AI Backend

Flask service that accepts coin/currency photos from the CashCatch Glide app and
returns an error screening result with a rough value range.

## How it works

1. **Decode + normalize** - JPEG/PNG/WebP/BMP in, EXIF rotation applied, alpha
   flattened.
2. **Quality gate** - resolution, focus (Laplacian variance), exposure, glare
   and framing are measured. A photo that cannot support a verdict comes back as
   `Inconclusive` with retake advice instead of a confident guess.
3. **Classification**, using whichever engine is available:
   - `model` - a TFLite classifier in `models/`, used automatically when a
     model file and runtime are present (see *Model pipeline*). Probabilities are
     returned via `engine.py`.
   - `heuristic` - fallback when no model or runtime is present. **It never names
     a variety.** It reports `No Error Detected`, or `Inconclusive` when the
     quality gate rejects the photo, and puts its raw measurements in `signals`.
     The one cue it had - focus-gated edge periodicity with a lag band scaled to
     the coin - did not separate the classes: over 60 rendered coins, normal
     coins scored *higher* than doubled ones (median 0.39 vs 0.20; 7/40 normal and
     3/20 doubled passed 0.55). Any threshold on that cue gave more false variety
     claims than true ones, so it is reported as a signal rather than a finding.
     Surface activity (scratches, damage, heavy relief) is likewise informational:
     normal design relief produces the same strong local edges as a crack.
4. **Value estimate** - a catalogue of U.S. error types with per-denomination
   ranges, narrowed by screening severity. Ranges are rough retail figures for
   circulated examples, **not an appraisal**.

> Both engines screen; neither certifies. See *Model pipeline* for what has and
> has not been validated.

## Model pipeline (no model shipped yet)

The training pipeline is built and wired to the API, but **`models/` is empty on
purpose**: nothing has reached a bar worth deploying, and a model that scores near
chance is worse than the heuristic it would replace. The service therefore runs
the heuristic engine and reports it in `engine`.

What exists:

* `training/synth.py` renders labelled coin photos - planchet, rim, device, legend
  ticks, mint mark, lighting ramp - with a per-class mutation for `No Error
  Detected`, `Doubled Die`, `Die Crack / Cud`, `Off-Center Strike` and `Clipped
  Planchet`, plus photographic augmentation (noise, blur, rotation, JPEG).
* `training/train_model.py` renders disjoint train/validation/test splits, trains
  the CNN, converts to TFLite, verifies the exported artifact and writes
  `models/coin_model.tflite`, `models/labels.json` and `models/model_card.json`.
* `engine.py` loads whatever model is present (float or quantized, with label and
  dequantization handling) and the API prefers it over the heuristic.

**What the runs actually measured.** On a held-out synthetic split (disjoint seeds)
the best run reached about **0.55 validation accuracy** (chance is 0.20) and then
destabilised to 0.25, while training accuracy climbed past 0.6 - the network was
memorising individual rendered coins instead of the class cue. Probe runs of 6-10
epochs at 96 px stayed at chance. Those are the numbers that kept the artifacts
out of the repo; the script now prints a warning when a run fails to beat chance.

**Why synthetic data is a dead end here.** Labelled photographs of real die
varieties are not available in this project. Synthetic renders are cleaner and
more regular than a phone photo of a worn coin, so accuracy on them says nothing
about real coins - and the runs above did not even reach that bar. A real labelled
dataset (or a far longer run at higher input resolution) is the missing piece, not
more code.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Uploader page in a browser, service info for API clients |
| `GET` | `/demo` | Uploader page, always HTML |
| `GET` | `/healthz` | Render health check |
| `POST` | `/analyze` | Screen a coin photo |

`POST /analyze` accepts either:

* **multipart/form-data** with an `image` file (plus optional `denomination`)
* **JSON** with `image_base64` (data-URL prefixes are stripped) and optional
  `denomination`

`denomination` accepts `penny`, `nickel`, `dime`, `quarter`, `half_dollar`,
`dollar`, or aliases such as `1c`, `25c`, `quarter`; anything else becomes
`unknown` and uses the widest range for the detected error.

```bash
curl -X POST http://127.0.0.1:5000/analyze \
  -F "image=@coin.jpg" \
  -F "denomination=quarter"
```

```json
{
  "status": "ok",
  "engine": "model",
  "result": {
    "error_type": "Doubled Die",
    "confidence": 0.91,
    "confidence_kind": "model_probability",
    "severity": "high",
    "denomination": "quarter",
    "estimated_value": {"min_usd": 40.0, "max_usd": 350.0, "formatted": "$40 - $350"},
    "notes": ["Classification comes from the installed TFLite model."],
    "signals": {}
  },
  "candidates": [
    {"error_type": "Doubled Die", "confidence": 0.91},
    {"error_type": "No Error Detected", "confidence": 0.06},
    {"error_type": "Die Crack / Cud", "confidence": 0.02}
  ],
  "quality": {"ok": true, "score": 0.78, "flags": [], "metrics": {}, "advice": []},
  "disclaimer": "Automated screening only. ..."
}
```

Errors are JSON with an `error` and `status` field: `400` bad request or bad
base64, `413` over the upload limit, `415` undecodable image.

Without a trained model in `models/`, expect `engine: "heuristic"` and
`error_type: "No Error Detected"` (or `"Inconclusive"` for a poor photo). The
`model` values in the example above require a model - see *Model pipeline*.

## Configuration

| Env var | Default | Meaning |
| --- | --- | --- |
| `PORT` | `5000` | Bind port (Render sets this) |
| `MAX_UPLOAD_MB` | `12` | Largest accepted upload |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS allowlist, or `*` |
| `MODEL_PATH` | `models/coin_model.tflite` | Optional TFLite classifier |
| `MODEL_LABELS` | `labels.json` beside the model | Class names, JSON array or `{"labels": [...]}` |
| `LOG_LEVEL` | `INFO` | Python logging level |

## Local development

```bash
pip install -r requirements.txt -r requirements-ml.txt
pip install -r requirements-dev.txt
python app.py          # http://127.0.0.1:5000
pytest -q
```

Without `requirements-ml.txt` the service still runs, using the heuristic engine.

## Retraining

```bash
pip install -r requirements-train.txt
python -m training.train_model --per-class 500 --epochs 25
```

The script renders fresh train/validation/test splits (disjoint seeds), trains
the CNN with a cosine learning-rate schedule, keeps the best validation weights,
converts to TFLite (dynamic-range quantized) and writes
`models/coin_model.tflite`, `models/labels.json` and `models/model_card.json`
with the confusion matrix and per-class recall. It prints a warning and says not
to ship the artifacts when test accuracy fails to beat chance.

Usage on this CPU: roughly 20 s per epoch at 96 px with 4,000 images, so a
30-epoch run is about 10 minutes. Check `models/model_card.json` for the numbers
before deploying, and confirm `GET /healthz` reports `"engine": "model"`.

To add a class, extend `CLASSES` in `training/synth.py`, teach the renderer the
matching mutation, and use a label that exists in `catalog.py` (or add a
`VALUE_TABLE` entry) so the API can attach a value range.

## Deploying to Render

`render.yaml` is a ready blueprint (Python 3.12, gunicorn, health check on
`/healthz`) and installs both `requirements.txt` and `requirements-ml.txt`
(`ai-edge-litert`, the small inference runtime):

1. Push this repo to GitHub.
2. In Render choose **New > Blueprint** and pick the repo.
3. Render reads `render.yaml`; no manual start command is needed.

As a plain Web Service, use
`pip install -r requirements.txt -r requirements-ml.txt` to build and
`gunicorn --workers 2 --timeout 60 --bind 0.0.0.0:$PORT app:app` to start. The app
binds `$PORT` itself when started with `python app.py`.

## Bringing your own model

1. Export any Keras classifier as TFLite:
   ```python
   converter = tf.lite.TFLiteConverter.from_keras_model(model)
   open("models/coin_model.tflite", "wb").write(converter.convert())
   ```
2. Add `models/labels.json` with class names in output order
   (`["Doubled Die", "Die Crack / Cud", "No Error Detected", ...]`).
3. Install an ML runtime (`requirements-ml.txt`) and point `MODEL_PATH` at the
   file if it is not the default.
4. Restart - `GET /healthz` reports `"engine": "model"`.

Class names that match catalogue entries (`Doubled Die`, `Die Crack / Cud`,
`Off-Center Strike`, `Clipped Planchet`, `Repunched Mint Mark`,
`No Error Detected`) get value estimates; other labels are returned without one.
