# Cloud Okta Estimation Pipeline

A command-line tool that estimates cloud cover in **WMO Okta** (0–8) from satellite imagery using **SAM 2.1 zero-shot segmentation**, **TIIDI dust suppression**, and the **WMO Code 2700** conversion standard.

Accepts **GeoTIFF** images (recommended) as well as **standard image formats** (PNG, JPEG, BMP, etc.). Non-GeoTIFF inputs are automatically converted with a synthetic georeference and a colored warning is displayed.

## Overview

The pipeline processes a georeferenced satellite image through four stages:

```
Image Input (GeoTIFF, PNG, JPEG, …)
    │
    ▼
┌─────────────────────────────────────────────┐
│  Phase 0 — Format Detection                 │
│  Non-GeoTIFF / missing CRS → auto-convert   │
│  to temp GeoTIFF with synthetic EPSG:4326   │
│  ⚠ Colored warning printed to stderr        │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────┐
│  Phase 1 — Data Ingestion                   │
│  torchgeo RasterDataset + GridGeoSampler    │
│  Lazy COG loading → spatially aligned tiles │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────┐
│  Phase 2 — Cloud Segmentation               │
│  SAM 2.1 (sam2-hiera-large) + GroundingDINO │
│  Zero-shot text-prompted cloud detection    │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────┐
│  Phase 3 — Physics Post-Processing          │
│  Noise filtering (saturated/dark pixels)    │
│  TIIDI dust suppression (optional, if TIR)  │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────┐
│  Phase 4 — WMO Okta Conversion              │
│  Cloud Fractional Cover → Okta (0–8)        │
│  Output: console + mask GeoTIFF + JSON      │
└─────────────────────────────────────────────┘
```

## Installation

### Prerequisites

- **Python 3.10+** (tested with Python 3.12)
- **~4 GB disk** for model weights (SAM 2.1 + GroundingDINO + BERT)
- **GPU recommended** (CUDA or Apple MPS); CPU fallback supported

### Quick Install

```bash
chmod +x setup.sh
./setup.sh
```

This will:
1. Verify Python version
2. Check for system-level GDAL
3. Create a `.venv` virtual environment
4. Install all Python dependencies from `requirements.txt`
5. Pre-download SAM 2.1, GroundingDINO, and BERT model weights

### Manual Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### Dependencies

| Package | Version | Purpose |
|---|---|---|
| torch | ≥2.1.0 | Deep learning backend |
| torchgeo | ≥0.6.0 | Geospatial data loading and sampling |
| segment-geospatial | ≥0.12.0 | LangSAM wrapper for SAM 2.1 |
| groundingdino-py | ≥0.4.0 | Text-prompted object detection |
| transformers | ≥4.30, <5.0 | BERT tokenizer for GroundingDINO |
| rasterio | ≥1.3.0 | GeoTIFF I/O |
| numpy | ≥1.24.0 | Array operations |
| Pillow | ≥10.0.0 | Image resizing |

> **Note:** `transformers` must be pinned below 5.0 — version 5.x removed `BertModel.get_head_mask`, which breaks GroundingDINO.

## Usage

### Basic

```bash
source .venv/bin/activate
python calculate_oktas.py <image.tif>      # GeoTIFF (recommended)
python calculate_oktas.py <photo.png>      # Standard image (auto-converted)
```

### Full Options

```bash
python calculate_oktas.py <image.tif> \
    --grid-size 0.01 \
    --rgb-bands 1 2 3 \
    --tir-bands 4 5 6 \
    --output-mask cloud_mask.tif \
    --output-json results.json \
    --box-threshold 0.24 \
    --text-threshold 0.24 \
    --tiidi-threshold -1.0 \
    --device mps
```

### CLI Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `image_path` | positional | — | Path to a satellite image (GeoTIFF recommended; PNG, JPEG, BMP also accepted) |
| `--grid-size` | float | 0.01 | Grid cell size in CRS units (degrees for EPSG:4326). Smaller = finer patches, more memory |
| `--rgb-bands` | 3 ints | 1 2 3 | 1-based band indices for the visible R, G, B channels |
| `--tir-bands` | 3 ints | None | 1-based band indices for TIR 8.7 µm, 10.8 µm, 12.0 µm. Required for TIIDI dust suppression |
| `--output-mask` | path | None | Write the binary cloud mask as a single-band GeoTIFF |
| `--output-json` | path | None | Write results (CFC %, Okta, metadata) as JSON |
| `--box-threshold` | float | 0.24 | GroundingDINO box confidence threshold (0–1) |
| `--text-threshold` | float | 0.24 | GroundingDINO text association threshold (0–1) |
| `--tiidi-threshold` | float | -1.0 | TIIDI dust suppression threshold in Kelvin |
| `--device` | choice | auto | Force device: `cuda`, `mps`, or `cpu`. Auto-detects by default |

## Pipeline Stages in Detail

### Standard Image Support

When the input is **not a GeoTIFF** or **lacks a valid CRS**, the tool:

1. Prints a **bold yellow warning** to stderr:
   ```
   WARNING: Image format is 'PNG', not GeoTIFF. A synthetic georeference
   (EPSG:4326) will be assigned. Spatial coordinates in outputs are meaningless.
   ```
2. Converts the image to a temporary 3-band GeoTIFF with a synthetic EPSG:4326 georeference.
3. Runs the full segmentation pipeline on the temporary file.
4. Cleans up the temporary file after processing.

> **Note:** CFC and Okta values are still meaningful, but all spatial metadata (coordinates, bounding boxes) in outputs will be synthetic and should not be used for geographic analysis.

### Phase 1 — Data Ingestion (torchgeo)

The image is loaded lazily via **torchgeo's `RasterDataset`** and divided into spatially aligned grid cells using **`GridGeoSampler`** with `Units.CRS`. This avoids loading the entire image into memory — critical for large satellite scenes.

Each grid cell is yielded as a PyTorch tensor with its geographic bounding box, enabling per-patch processing with correct georeferencing.

### Phase 2 — Zero-Shot Cloud Segmentation (SAM 2.1)

Each grid patch is fed to **LangSAM** (`samgeo.text_sam`), which combines:

- **GroundingDINO** (SwinB backbone): text-prompted object detection that localizes regions matching a natural-language query
- **SAM 2.1** (sam2-hiera-large): high-resolution mask generation from the detected bounding boxes

The text prompt used is:

> *"segment all atmospheric clouds, exclude terrestrial dust and smoke"*

This zero-shot approach requires **no training data and no fine-tuning**. The model weights are downloaded once and cached locally.

If a patch triggers an out-of-memory error, it is logged and assigned an empty (all-clear) mask so the pipeline continues with partial results rather than crashing.

### Phase 3 — Physics Post-Processing

#### Noise Filtering

Saturated pixels (any band > 95% of maximum) and very dark pixels (mean < 5% of maximum) are forced to clear-sky regardless of what the segmentation model predicted. This removes common artifacts from sensor saturation and deep shadows.

#### TIIDI Dust Suppression (optional)

When thermal infrared (TIR) bands are available, the **Thermal Infrared Integrated Dust Index** is computed:

$$\text{TIIDI} = BT_{8.7} - 2 \times BT_{10.8} + BT_{12.0}$$

**Physics basis:** Saharan (and other silicate-rich) mineral dust produces a strong absorption feature near 8.7 µm due to Si–O bond stretching, while remaining transparent at 10.8 µm and 12.0 µm. This creates strongly negative TIIDI values for dust-laden pixels. Ice and water clouds exhibit broadly uniform emissivity across these wavelengths, yielding TIIDI values near zero.

Pixels flagged as cloud with $\text{TIIDI} < \text{threshold}$ (default −1.0 K) are reclassified as clear-sky. This prevents massive Okta inflation during Saharan dust intrusion events.

### Phase 4 — WMO Code 2700 Okta Conversion

**Cloud Fractional Cover (CFC)** is calculated as the percentage of cloud pixels in the full stitched mask (NaN/NoData pixels excluded from both numerator and denominator).

CFC is then converted to **Okta** (0–8) using the strict WMO Code 2700 piecewise step function:

| CFC | Okta | Rule |
|---|---|---|
| 0% | 0 | Exactly clear sky |
| 0% < CFC < 100% | $\min(\lceil \text{CFC} / 12.5 \rceil,\ 7)$ | Ceiling function, capped at 7 |
| 100% | 8 | Exactly overcast |

**Boundary examples:**

| CFC (%) | Calculation | Okta |
|---|---|---|
| 0.0 | Exact zero | 0 |
| 0.5 | ⌈0.04⌉ = 1 | 1 |
| 12.5 | ⌈1.0⌉ = 1 | 1 |
| 45.0 | ⌈3.6⌉ = 4 | 4 |
| 75.0 | ⌈6.0⌉ = 6 | 6 |
| 99.5 | min(⌈7.96⌉, 7) = 7 | 7 |
| 100.0 | Exact full cover | 8 |

> **Key constraint:** 8 Oktas is strictly reserved for 100% coverage. Any CFC below 100% is capped at 7 Oktas.

## Output Formats

### Console

```
Cloud Fractional Cover: 71.16% → 6 Okta(s)
```

### Cloud Mask GeoTIFF (`--output-mask`)

Single-band uint8 GeoTIFF with the same CRS and transform as the input. Pixel values: `1` = cloud, `0` = clear.

### Results JSON (`--output-json`)

```json
{
  "cfc_percent": 71.1563,
  "okta": 6,
  "image_path": "/absolute/path/to/image.tif",
  "grid_size": 0.01,
  "tiidi_applied": false,
  "dust_pixels_suppressed": 0
}
```

## Project Structure

```
├── calculate_oktas.py   # Main pipeline (single-file CLI)
├── requirements.txt     # Pinned Python dependencies
├── setup.sh             # Automated install script
├── background.md        # Architectural reference document
├── README.md            # This file
└── test_data/           # Sample test images
```

## Device Support

The pipeline auto-detects the best available compute device:

1. **CUDA** — NVIDIA GPU (fastest)
2. **MPS** — Apple Silicon GPU (Metal Performance Shaders)
3. **CPU** — Universal fallback (slowest)

Override with `--device cuda|mps|cpu`.

## Limitations

- **Standard image formats** (PNG, JPEG, BMP, etc.) are supported via automatic conversion. A bold yellow warning is printed when spatial coordinates are synthetic.
- **TIIDI dust suppression** requires three specific TIR bands (8.7, 10.8, 12.0 µm). If the image has only visible bands, TIIDI is skipped.
- **Zero-shot segmentation** accuracy depends on image quality and the visual characteristics of clouds. Performance may degrade on heavily processed or false-color composites.
- **Memory:** SAM 2.1 + GroundingDINO require ~3–4 GB VRAM. Reduce `--grid-size` if running into OOM errors.
