# ArtFAE-Net

Attribute-guided emotion recognition in visual art. This release keeps source code, the raw training dataset, and inference weights in **one GitHub repository**. Git LFS stores only the raw images and intended weights. No push has been performed; publication needs owner approval of destination, visibility, and dataset redistribution permission. See [publication notes](deployment/DATA_RIGHTS.md).

## Run inference without the dataset (Ubuntu / Python 3.12)

The prepared destination is `https://github.com/nawazpatana/ArtAFE.git`, branch `release/artfae-raw-lfs-20261108`. The clone commands work after the approved first push.

```bash
sudo apt-get update
sudo apt-get install git-lfs python3.12-venv
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/artfae-raw-lfs-20261108 https://github.com/nawazpatana/ArtAFE.git
cd ArtAFE
git lfs pull --include="app/assets/models/**/best.pt,app/assets/clip/pytorch_model.bin" --exclude=""
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# CPU deployment. On a GPU host, choose the torch build matching its driver instead.
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r app/requirements.txt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 python deployment/smoke.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 streamlit run app/streamlit_app.py --server.address=127.0.0.1 --server.port=8501
```

When using VS Code Remote SSH to Shoal, those commands run on **Shoal**, not on your Ubuntu laptop. Forward port 8501 in VS Code's Ports panel, then open the forwarded local URL. Keep this unauthenticated research demo on the loopback address for that workflow. No FastAPI entry point exists in the inspected project; do not use an invented `uvicorn main:app` command.

Ordinary Git also downloads the annotation CSVs and manifests (about 157 MB uncompressed), even in this inference workflow. The selective LFS pull downloads only the encoder and ten trained heads; none of the training images is downloaded.

Inference uses `app/inference.py`, `src/artfae/`, and `artfae_balance/`. It requires ten `best.pt` files at `app/assets/models/{r1,r3}/s{42,43,44,45,46}/`, each seed's `config.json`, `dims.json`, fitted `normalizer.json`, plus `priors.json`, `presence.json`, `attr_percentiles.json`, `results.json`, and the bundled examples. Small JSON files are ordinary Git. [Exact weight sizes and hashes](deployment/INFERENCE_FILES.json) are recorded.

The encoder is bundled in `app/assets/clip/` at `openai/clip-vit-large-patch14-336` revision `ce19dc912ca5cd21c8a653c79e251e808ccabcd1`. It loads strictly from local files; it never needs the training images or a Hugging Face download. Override with `ARTFAE_CLIP_PATH` or relocate all assets with `ARTFAE_ASSETS` (absolute paths recommended). A Git LFS pointer is not a usable checkpoint: finish the selective pull first.

Preprocessing uses EXIF transpose, RGB conversion, JPEG draft loading, the pinned CLIP processor's resize/336-pixel centre crop, L2-normalized global/text features, and 24×24 patch pooling to 7×7 with float16 rounding. The 28 measurements use `rgb256-v1`, normalized with each seed's saved training mean/std. Class order: `amusement, awe, contentment, excitement, anger, disgust, fear, sadness, something_else`. Default R1 averages five seed softmax distributions; optional prior correction is off. R3 uses its five saved presence heads and fitted presence offsets.

For a CPU container after the inference-only LFS pull:

```bash
docker build -t artfae-net .
docker run --rm -p 127.0.0.1:8501:8501 artfae-net
```

The Docker context excludes the raw dataset and research outputs. Docker build requires internet access to install packages; model loading is offline. The Docker build and a brand-new dependency installation are not certified by the local smoke test; see [validation report](deployment/RELEASE_REPORT.md).

## Download and verify the raw dataset; reproduce training

From the same clone, download the original raw image files directly with Git LFS:

```bash
git lfs pull --include="archive/images/**,data/images_unique_backup/**" --exclude=""
python deployment/dataset.py
# Equivalent standard SHA-256 verification from the repository root:
sha256sum --check dataset/SHA256SUMS
```

No archive or extraction step is needed. The original directory structure is retained:

| Path | Storage | Contents |
|---|---|---|
| `archive/images/` | Git LFS | 49,011 cleaned artwork JPGs |
| `clean_artemis/images` | Git symlink | `../archive/images`, reusing the single image tree |
| `data/images_unique_backup/` | Git LFS | Four additional original artwork JPGs |
| `data/` | Ordinary Git for CSV/JSON | Train/validation/test manifests, annotations and selection metadata |
| `artemis_official_data/official_data/` | Ordinary Git | Original official annotation CSV |
| `clean_artemis/prepared/` | Ordinary Git | Prepared quarantine metadata |
| `dataset/` | Ordinary Git | Source-file hashes and verification manifests |

There are 49,039 regular dataset files plus the image-directory symlink. Small text manifests/configuration remain ordinary Git. The largest dataset file, the 69,735,455-byte official annotation CSV, is also ordinary Git; GitHub may issue its large-file warning, but it is below the ordinary-Git 100 MiB file limit. The 49,015 image files use narrow directory-specific LFS rules. Existing model weights remain in LFS. No cached feature arrays, duplicate ZIP, duplicate image tree, or split archive part is included.

The complete raw dataset is 19,455,594,388 bytes. Download sizes and unique LFS object storage are in [the release report](deployment/RELEASE_REPORT.md). [Every original source file, size and SHA-256](dataset/SOURCE_FILES.json) is recorded. Hash verification checks all raw files and the symlink; inference-only clones should run it only after the dataset image pull.

The current app uses the **Phase B R1/R3 recipe**, not the older baseline CLI defaults. Keep the fixed split CSVs and row order. The following re-extracts training/validation features from the restored files and trains the same conditions and seed set, into a new run directory:

```bash
python -m pip install -r deployment/requirements-training.txt
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DISABLE_SAFETENSORS_CONVERSION=true
for split in train val; do
  python -m artfae_balance.extract_features_backbone \
    --manifest "data/artemis_balanced/${split}.csv" \
    --image-dir clean_artemis/images --out "features_l14/${split}" \
    --model "$PWD/app/assets/clip" \
    --revision ce19dc912ca5cd21c8a653c79e251e808ccabcd1 --batch 64 --pool-grid 7
done
python runs/revision_B/code/train_abl.py --step 1 --conditions R1 R3 \
  --seeds 42 43 44 45 46 --out-subdir reproduction_20261108
```

Run GPU jobs only within your authorized Shoal allocation. Training uses AdamW, lr 3e-4, weight decay 0.01, batch 32, at most 20 epochs, cosine schedule, patience 5, and selection by validation soft cross-entropy. R3 adds the balanced sampler and presence BCE at 0.3. Full training was not repeated for release preparation; hardware arithmetic and dependency differences can change results. Do not train on test or fresh holdout data.

The historical `PROJECT_INDEX.md`, papers, run configs and hash ledgers are retained as research records. Some describe artifacts and external fresh-holdout WikiArt files not shipped here. Original hash ledgers are not a certification of modified portable release scripts; the original project and history remain untouched. End-to-end reproduction of the separate fresh-holdout study needs its external source dataset and is outside this raw training dataset.

## Local release and publishing

See [release report](deployment/RELEASE_REPORT.md) and [publication notes](deployment/DATA_RIGHTS.md). LFS per-file limits are currently 2 GB for Free/Pro, 4 GB for Team, and 5 GB for Enterprise Cloud: https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage . Every included model is below 2 GB; none needs splitting or reconstruction. All individual raw images are below that conservative limit too. Account storage/bandwidth allowance and billing must be checked by the owner before pushing.

The prepared repository has independent clean history on a new release branch. Do not push from the original working tree or force-push. Only after destination, visibility, and redistribution approval:

```bash
git push --set-upstream origin release/artfae-raw-lfs-20261108
```
