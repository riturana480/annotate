# LabelLoop: AI-assisted image annotation that learns from you

LabelLoop is a general-purpose web app for labelling objects in any kind of image (street scenes, medical images, products, documents, animals) with boxes and polygon masks. Each project has its own user-defined labels; no dataset or class is built in. AI helps in three ways, and each one works for new image types and new classes:

1. **Suggestions from the first image, adapting from the second.** A text-prompted, open-vocabulary model (SAM 3, or YOLOE-26 when SAM 3 weights are not available) proposes every object of every class before you click anything. As soon as you label an image, the objects you labelled become *examples* (YOLOE visual prompts): each class gets a prototype from your examples, blended with its text prompt, so suggestions adapt to classes and image types that words describe badly (a polyp, a defect, a cell type) without any training. You accept, reject or refine each suggestion.
2. **Click to segment.** One click on an object gives a polygon mask (SAM 2.1). More clicks, positive or negative, fix it. The image is encoded once, so every later click takes milliseconds.
3. **A model trained on your labels.** Every *N* labelled images, a YOLO26-seg model fine-tunes in the background. It competes with the zero-shot model on held-out images you labelled, and the better one serves suggestions. The next image is the one the model is least sure about (active learning).

The app also **measures itself**. Every click, accepted suggestion and second is logged per image, and a built-in **user-study mode** assigns images to manual or assisted labelling, balanced across annotators. That is how the effort-saving numbers in the report were produced.


---

## Run it

```bash
docker compose up --build          # any machine, CPU
# with an NVIDIA GPU (needs the NVIDIA Container Toolkit):
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Open **http://localhost:8000**. On first use, the model weights (~350 MB) download into the `labelloop-data` volume and are kept there.

| Service | What it does |
|---|---|
| `api` | FastAPI: REST API, serves the React app, runs suggestions and click-to-segment |
| `worker` | trains learners, pre-labels uploads, re-ranks the pool by uncertainty |
| `db` | PostgreSQL |

**SAM 3 (optional, best zero-shot quality).** Meta's SAM 3 weights are gated, so they cannot download automatically. Request access at https://huggingface.co/facebook/sam3, download `sam3.pt`, and copy it into the volume:
`docker compose cp sam3.pt api:/data/weights/sam3.pt`, then `docker compose restart`. Without it, LabelLoop uses YOLOE-26.

### Use it in 60 seconds

1. **New project** → type your own classes, leave them empty and let LabelLoop *suggest classes from your images* after the upload (a prompt-free model with a vocabulary of about 4,600 object names), *Paste a label list* (one class per line, `name: what to look for`), or *Copy labels from a COCO file*. Any image domain and any labels work; nothing is hard-coded. The *prompt* is what the zero-shot model looks for, and the *name* is what gets exported. Example lists, including the TACO litter classes used in the evaluation, are in [docs/label_sets/](docs/label_sets/).
2. **Images** tab → drop images of any kind (JPG, PNG, TIFF incl. 16-bit, WebP, DICOM) or a `.zip`. A zip in COCO or YOLO format (exported by LabelLoop, CVAT, Label Studio, Roboflow...) brings its labels along, so you can continue or correct an existing dataset. The worker pre-labels the rest in the background.
3. **Start labelling.** Dashed yellow shapes are suggestions. Press <kbd>A</kbd> to accept the best one, <kbd>Shift</kbd>+<kbd>A</kbd> to accept all, <kbd>X</kbd> to reject and <kbd>R</kbd> to refine with clicks. Click anything that was missed, press <kbd>Enter</kbd> to keep the shape, and press <kbd>D</kbd> for done and next image.
4. **Model** tab: watch the learner overtake the zero-shot model.
5. **Effort saved** tab: compare manual and assisted time per object.
6. **Export**: COCO, YOLO-seg, YOLO-det or Pascal VOC, as a zip that includes the images.

### Keyboard

| Key | Action |
|---|---|
| <kbd>S</kbd> <kbd>B</kbd> <kbd>P</kbd> <kbd>V</kbd> | click-to-segment · box · polygon · select/edit |
| left click / right click (or Shift-click) | add a positive / negative point (click tool) |
| drag | box prompt (click tool) or draw a box (box tool) |
| <kbd>Enter</kbd> | keep the segment / close the polygon |
| <kbd>A</kbd>, <kbd>Shift</kbd>+<kbd>A</kbd>, <kbd>Tab</kbd>, <kbd>R</kbd>, <kbd>X</kbd> | accept best, accept all, next suggestion, refine, reject |
| <kbd>1</kbd>–<kbd>9</kbd> | choose class (also changes the selected shape) |
| <kbd>Ctrl</kbd>+<kbd>Z</kbd> / <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>Z</kbd> | undo / redo |
| <kbd>Space</kbd>+drag, wheel, <kbd>F</kbd> | pan, zoom, fit |
| <kbd>D</kbd> | done, next image |

### Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `LL_DEVICE` | `auto` | `cpu`, `0` (first GPU) or `auto` |
| `LL_ZERO_SHOT_MODEL` | `auto` | `sam3.pt` if present, else `yoloe-26l-seg.pt` (GPU) / `yoloe-26s-seg.pt` (CPU) |
| `LL_SAM_MODEL` | `auto` | `sam2.1_b.pt` (GPU) / `sam2.1_t.pt` (CPU) |
| `LL_LEARNER_BASE` | `auto` | `yolo26s-seg.pt` (GPU) / `yolo26n-seg.pt` (CPU) |
| `LL_LEARNER_EPOCHS`, `LL_LEARNER_IMGSZ` | 60, 960 (GPU) | fine-tuning budget per round |
| `LL_AUTO_TRAIN_EVERY` | 25 | default retraining interval for new projects |
| `LL_EXEMPLAR_BLEND` | 0.5 | few-shot suggestions: weight of your labelled examples vs. the text prompt; `0` = text prompts only |
| `LL_DISCOVERY_MODEL` | `yoloe-26s-seg-pf.pt` | prompt-free model behind *Suggest classes from my images*; empty = off |
| `LL_TILES` | 2 | suggestions on the full image plus 2×2 overlapping tiles (sliced inference); `1` = full image only |
| `LL_LEARNER_MODE` | `auto` | `auto` = each round trains a YOLOE linear probe (`LL_LINEAR_BASE`) and a full fine-tune of `LL_LEARNER_BASE`, and keeps the better one on the project's validation images; `full` or `linear` = only that one |
| `LL_LINEAR_BASE` | `yoloe-26s-seg.pt` | starting point of the linear-probe candidate |
| `LL_LEARNER_LR0` | 0 | learning rate; 0 = Ultralytics default, otherwise AdamW at this rate |
| `LL_LEARNER_BATCH` | 0 | training batch size; 0 = automatic |
| `LL_ML_BACKEND` | `ultralytics` | `lite` = no deep learning (GrabCut click-to-segment only), used for CI |

### Small GPUs (4 GB, e.g. GTX 1650)

The API and the worker share the GPU, so pick lighter models. Put this in a file named `.env` next to `docker-compose.yml`:

```
LL_ZERO_SHOT_MODEL=yoloe-26s-seg.pt
LL_SAM_MODEL=sam2.1_s.pt
LL_LEARNER_BASE=yolo26s-seg.pt
LL_LEARNER_IMGSZ=640
LL_LEARNER_EPOCHS=50
LL_LEARNER_BATCH=2
```

Which learner is better depends on the domain: a YOLOE linear probe learns faster on litter (TACO) but plateaus on endoscopy images (Kvasir-SEG), where full fine-tuning wins by a wide margin (see the results). With the default `LL_LEARNER_MODE=auto` the app trains both each round and keeps the better one, so no tuning is needed. On a slow GPU, `LL_LEARNER_MODE=full` halves the training time.

### Develop

```bash
cd backend && pip install -r requirements.txt && LL_EMBEDDED_WORKER=1 uvicorn app.main:app --reload
cd frontend && npm install && npm run dev        # http://localhost:5173, proxies /api to :8000
cd backend && pip install -r requirements-dev.txt && pytest -q   # no GPU or downloads needed
```

---

## Architecture

```mermaid
flowchart LR
  UI["React + Konva annotator"] -- REST --> API["FastAPI api"]
  API -- "click / box prompt" --> SAM["SAM 2.1<br/>(cached image embedding)"]
  API -- "cached suggestions" --> DB[(PostgreSQL)]
  W["worker"] -- polls jobs --> DB
  W -- "text prompts" --> ZS["SAM 3 / YOLOE-26<br/>zero-shot"]
  W -- "fine-tune on confirmed labels" --> L["YOLO26-seg learner"]
  W -- "champion vs challenger<br/>on held-out labelled images" --> DB
  W -- "uncertainty re-ranking" --> DB
  API -- "COCO / YOLO / VOC zip" --> UI
```

* `backend/app/ml/`: one interface per model role (`ZeroShotDetector`, `PromptSegmenter`, `Learner`), with Ultralytics implementations and a deep-learning-free fallback, so models can be swapped without touching the API.
* `backend/app/services/`: proposals and uncertainty, training rounds, exporters, COCO metrics (pycocotools) and effort accounting.
* `backend/app/db.py`: projects, classes, images, annotations (with provenance: manual / zero-shot / learner / SAM, and whether a suggestion was accepted unchanged), cached predictions, model versions, jobs, and the per-image effort logs plus raw UI events.
* `frontend/src/pages/Annotator.tsx`: the canvas, tools, keyboard flow and event logging.

Design decisions worth knowing:
* **Any image format is normalised at upload.** 16-bit and float images (medical, microscopy) are contrast-stretched to 8 bit instead of clipped, transparent PNGs get a white background, and EXIF orientation is applied to the pixels. Phone photos store rotation in EXIF. Browsers honour it, but OpenCV and most exporters don't, so without this every label would be misaligned.
* **Stable train/validation split per image** (hash of the image id), so successive model versions are compared on the same images and validation images never leak into training.
* **Conservative promotion.** The learner only replaces the zero-shot model if it is at least as good on validation images. Labels accepted unchanged from zero-shot suggestions favour the zero-shot model in that comparison, so a learner that wins is genuinely better. You can override this in the Model tab.

---

## Reproducing the evaluation

Everything in the report comes from the scripts in `eval/`. They run on the same code the app uses.

```bash
pip install -r backend/requirements.txt -r eval/requirements.txt
make data        # download TACO v1.0 (CC BY 4.0) and build 6-class splits: test / pool / annotate
make eval        # zero-shot + learning curves + simulated annotator + failure gallery + figures (GPU, ~2-3 h)
```

| Step | Script | Output |
|---|---|---|
| Data | `eval/prepare_taco.py` | `eval/data/taco6/{test,pool,annotate_gt}.json`, `annotate_upload.zip` |
| Model quality | `eval/run_models.py zero-shot` / `curve` | `results/metrics/*.json`, `results/learning_curve.json` |
| Effort, simulated | `eval/simulate_annotator.py` | `results/sim/summary.json`, `per_object.csv` |
| Effort, user study | `eval/user_study.py worklogs.csv` | `results/user_study.json`, `results/time_model.json` |
| Our dataset's quality | `eval/annotation_quality.py export.zip` | `results/annotation_quality.json` |
| Failure cases | `eval/failure_cases.py <model>` | `results/failures/<model>/README.md` + crops |
| Figures and tables | `eval/make_figures.py` | `results/figures/*.png`, `results/RESULTS.md` |

**Evaluating on another domain.** `eval/prepare_dataset.py` converts any dataset with mask images (binary or instance ids) or a COCO file into the same layout, so every script above runs on it unchanged:

```bash
# medical: Kvasir-SEG polyps (https://datasets.simula.no/kvasir-seg/)
python eval/prepare_dataset.py masks --images Kvasir-SEG/images --masks Kvasir-SEG/masks --class polyp --prompt polyp --out kvasir
# street scenes: Penn-Fudan pedestrians (https://www.cis.upenn.edu/~jshi/ped_html/)
python eval/prepare_dataset.py masks --images PennFudanPed/PNGImages --masks PennFudanPed/PedMasks --mask-suffix _mask --instances --class pedestrian --prompt "person | pedestrian" --out pennfudan --test-size 50
# then point the scripts at it
EVAL_DATA=eval/data/kvasir EVAL_RESULTS=eval/results_kvasir python eval/run_models.py zero-shot --models yoloe-26s-seg.pt --tiles 2
```

**Few-shot suggestions.** `eval/fewshot_eval.py` measures how much k labelled example images per class improve the zero-shot model (no training), for several text/visual blends, on any prepared dataset.

**User-study protocol** (about 30 minutes per person): create a project from `annotate_upload.zip` with *User-study mode* on. Each participant enters their name in the top bar, does 2 warm-up images, then labels 20 images. Half the images are manual and half are assisted, counterbalanced by name. Download the CSV from *Effort saved* and run `eval/user_study.py`.

## Licences and credits

LabelLoop's code is released under **AGPL-3.0**, the licence of the Ultralytics library it builds on. Third-party models and data keep their own licences: SAM 2.1 (Apache-2.0), SAM 3 (SAM License, gated), YOLOE-26 and YOLO26 (AGPL-3.0, Ultralytics), TACO (CC BY 4.0), Kvasir-SEG and Penn-Fudan (research use, cited in the report). Full references are in [docs/REFERENCES.md](docs/REFERENCES.md). No existing annotation tool was forked or wrapped: the canvas, tools and storage are written from scratch.
