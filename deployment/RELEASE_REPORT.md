# Raw-data release report — 2026-11-08 (Asia/Taipei)

The release at `/workspace/ArtFAE-Net/.release/ArtFAE-Net` publishes the actual raw dataset files in their original project directories. No archive parts are included. No push has been performed.

## Preservation and clean history

The complete previous archive-based release, including its Git history, 19 archive parts, and LFS object store, is preserved locally at `/workspace/ArtFAE-Net/.release/ArtFAE-Net-archive-release-20261108`. Its parent review documents were preserved with `-archive-20261108` suffixes. The original project, source files, dataset and Git history remain unchanged. The original repository's local `.git/info/exclude` still excludes `/.release/`.

This raw-data release has an independently initialized repository on **`release/artfae-raw-lfs-20261108`**. No commits, Git objects, or LFS objects were copied from the previous history. Only intended working files were copied, and the raw dataset was copied directly from the original project. Every copied raw file's SHA-256 was compared against its original. The final history audit checks that no `artfae-data.tar.part-*` path exists in any reachable commit and no previous archive-part OID is present among committed LFS pointers or in the new LFS object store.

Prepared remote: `https://github.com/nawazpatana/ArtAFE.git`. Remote authentication, branch availability, repository visibility, plan and billing allowance remain unverified. Before the first push, confirm the destination, public/private visibility and artwork/annotation redistribution permission, including bundled examples. This preparation does not grant a new license. See `DATA_RIGHTS.md`.

## Dataset layout and LFS coverage

- `archive/images/`: 49,011 JPGs in LFS.
- `data/images_unique_backup/`: four JPGs in LFS.
- `data/`: original CSV/JSON annotations, train/validation/test manifests and metadata in ordinary Git.
- `artemis_official_data/official_data/artemis_dataset_release_v0.csv`: original 69,735,455-byte annotation CSV in ordinary Git. It is below 100 MiB but may trigger GitHub's 50 MiB warning; it is deliberately retained as text in ordinary Git.
- `clean_artemis/prepared/`: original prepared metadata in ordinary Git.
- `clean_artemis/images`: original relative symlink to `../archive/images`, avoiding another image copy.

The dataset contains **49,039 regular files**, totaling **19,455,594,388 bytes**, plus one symlink. Of these, 49,015 images / 19,298,152,608 bytes use LFS, and 24 text files / 157,441,780 bytes use ordinary Git. The largest dataset file is the official annotation CSV at 69,735,455 bytes. The largest image is `archive/images/gustave-dore_the-deluge.jpg` at 32,443,139 bytes. Exact hashes and figures are in `STAGING_VERIFICATION.json`.

Existing inference LFS assets are unchanged: ten ensemble checkpoints and the CLIP encoder, totaling **1,742,572,491 bytes**. Logical LFS file bytes total **21,040,725,099 bytes** across **49,026 LFS paths**. All 49,026 LFS contents have distinct SHA-256 OIDs, so initial LFS storage and one cold full LFS download are both **21,040,725,099 bytes (19.60 GiB)**. Raw images alone are 19,298,152,608 bytes (17.97 GiB); model weights alone are 1,742,572,491 bytes (1.62 GiB). Future versions/users/CI downloads add storage or bandwidth. All individual LFS files are below 2 GB; no splitting or reconstruction is needed.

The largest release file is `app/assets/clip/pytorch_model.bin` at **1,711,974,081 bytes**. The upload manifest includes every tracked file and its storage type, byte size and LFS OID. Ordinary Git bytes include the raw text annotations even for inference-only clones; Git compression changes the actual transfer size. Inference-only LFS download remains 1,742,572,491 logical bytes.

## Validation

`DATASET_VERIFICATION.json`, `dataset/SOURCE_FILES.json` and `dataset/SHA256SUMS` record source-copy hash verification. The final audit checks exactly the expected image paths and eleven inference weight paths against the committed LFS pointer OIDs, confirms dataset text/config files remain ordinary Git, detects any extra LFS paths, checks absence of archive paths/OIDs throughout the new history, and runs Git/LFS integrity checks. Source verification preserves all original file bytes and does not rewrite CSV paths. The documented `deployment/dataset.py` verifies raw files directly without extraction.

The model loading and inference code are unchanged from the previously validated portable release: both R1/R3 ran offline from an inference-only fresh local clone; inference/UI tests passed 7 tests with 4 research-data-dependent skips; Streamlit startup and one-image training feature extraction passed. The raw-release fresh local clone also passed both R1/R3 offline predictions after an inference-only selective pull, with all 49,015 raw images left as undownloaded pointers. Both Git/LFS integrity checks passed; all 24 committed dataset text blobs matched original SHA-256 values. Results are recorded in `RAW_RELEASE_VALIDATION.json`. No full GPU training, clean dependency installation, or Docker build was performed; Docker is unavailable. Historical papers, project index and hash ledgers remain research records and may refer to external artifacts or the old packaging; use the root README for the current release workflows.

There is no FastAPI entry point. Start `streamlit run app/streamlit_app.py`, forwarding port 8501 if using Shoal via VS Code Remote SSH. The inference-only LFS include list selects weights; the dataset include list selects raw images. The default full `git lfs pull` retrieves both categories.

## Exact push after owner approval

```bash
export PATH="/workspace/ArtFAE-Net/.release/tools:$PATH"
git -C /workspace/ArtFAE-Net/.release/ArtFAE-Net push --set-upstream origin release/artfae-raw-lfs-20261108
```

This creates a new clean release branch. Do not force-push or push the preserved archive-based release. No remote changes have been made.
