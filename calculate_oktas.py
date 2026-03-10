#!/usr/bin/env python3
"""
calculate_oktas.py — Cloud Okta Estimation from Satellite Imagery
=================================================================
A CLI tool that ingests a Cloud Optimized GeoTIFF (COG), segments clouds
using SAM 2.1 zero-shot text prompting (no retraining required), applies
physics-based dust suppression via the TIIDI index, and outputs a discrete
WMO Code 2700 Okta cloud-cover value.

Architecture:
    COG → torchgeo lazy load → GridGeoSampler → LangSAM cloud segmentation
    → noise filtering → TIIDI dust suppression → CFC → WMO Okta

Usage:
    python calculate_oktas.py satellite.tif
    python calculate_oktas.py satellite.tif --grid-size 0.02 --output-mask mask.tif --output-json results.json
    python calculate_oktas.py satellite.tif --tir-bands 4 5 6 --tiidi-threshold -1.5
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _warn_color(msg: str) -> None:
    """Print a warning to stderr in bold yellow."""
    yellow = "\033[1;33m"
    reset = "\033[0m"
    print(f"{yellow}WARNING: {msg}{reset}", file=sys.stderr)


@dataclass
class BBox:
    """Simple bounding box with named attributes."""
    minx: float
    maxx: float
    miny: float
    maxy: float

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("okta")


# ---------------------------------------------------------------------------
# Phase E2: WMO Code 2700 — Okta Conversion (pure math, no deps)
# ---------------------------------------------------------------------------

def cfc_to_okta(cfc: float) -> int:
    """Convert Cloud Fractional Cover (%) to WMO Code 2700 Okta (0–8).

    Implements the strict piecewise step function:
        CFC = 0%           → 0 okta
        0% < CFC < 100%    → min(ceil(CFC / 12.5), 7)
        CFC = 100%          → 8 okta

    Boundary-condition examples:
        0.5%  → ceil(0.04)  = 1 ✓
        12.5% → ceil(1.0)   = 1 ✓
        45%   → ceil(3.6)   = 4 ✓
        75%   → ceil(6.0)   = 6 ✓
        99.5% → min(ceil(7.96), 7) = 7 ✓
    """
    if cfc <= 0.0:
        return 0
    if cfc >= 100.0:
        return 8
    return min(math.ceil(cfc / 12.5), 7)


# ---------------------------------------------------------------------------
# Phase E1: Cloud Fractional Cover
# ---------------------------------------------------------------------------

def calculate_cfc(cloud_mask: np.ndarray) -> float:
    """Return Cloud Fractional Cover as a percentage [0–100].

    Pixels with value > 0 are counted as cloud. NaN pixels are excluded
    from both numerator and denominator so that NoData regions do not
    artificially dilute the result.
    """
    if cloud_mask.size == 0:
        return 0.0
    valid = ~np.isnan(cloud_mask.astype(np.float64))
    total_valid = int(np.sum(valid))
    if total_valid == 0:
        return 0.0
    cloud_pixels = int(np.sum(cloud_mask[valid] > 0))
    return (cloud_pixels / total_valid) * 100.0


# ---------------------------------------------------------------------------
# Phase D: TIIDI — Thermal Infrared Integrated Dust Index
# ---------------------------------------------------------------------------

def compute_tiidi(
    bt_87: np.ndarray,
    bt_108: np.ndarray,
    bt_120: np.ndarray,
) -> np.ndarray:
    """Compute the Thermal Infrared Integrated Dust Index (TIIDI).

    The TIIDI exploits the differential absorption of silicate minerals
    across the thermal infrared window to discriminate mineral dust from
    ice/water clouds.

    Physics:
        Saharan (and other silicate-rich) dust produces a pronounced
        absorption feature near 8.7 µm caused by Si–O bond stretching,
        while remaining relatively transparent at 10.8 µm and 12.0 µm.
        This signature creates a strongly negative TIIDI value for dust-
        laden pixels. Conversely, ice and water clouds exhibit broadly
        uniform emissivity across these wavelengths, yielding TIIDI
        values near zero or slightly positive.

    Formula:
        TIIDI = BT_8.7 − 2 × BT_10.8 + BT_12.0

    Parameters
    ----------
    bt_87 : ndarray
        Brightness temperature array at 8.7 µm (Kelvin).
    bt_108 : ndarray
        Brightness temperature array at 10.8 µm (Kelvin).
    bt_120 : ndarray
        Brightness temperature array at 12.0 µm (Kelvin).

    Returns
    -------
    ndarray
        TIIDI values per pixel. Strongly negative → dust; ≈0 → cloud.

    Interpretation:
        TIIDI < threshold (e.g. −1.0 K)  →  likely mineral dust
        TIIDI ≥ threshold                 →  likely cloud or clear-sky
    """
    return bt_87 - 2.0 * bt_108 + bt_120


def suppress_dust(
    cloud_mask: np.ndarray,
    tiidi: np.ndarray,
    threshold: float = -1.0,
) -> tuple[np.ndarray, int]:
    """Suppress dust-contaminated pixels in the cloud mask using TIIDI.

    Pixels that are simultaneously flagged as cloud (mask > 0) AND exhibit
    a strong silicate dust signature (TIIDI < threshold) are reclassified
    as clear-sky (mask = 0). This prevents massive Okta inflation during
    Saharan dust intrusion events that fool the segmentation model.

    Parameters
    ----------
    cloud_mask : ndarray
        Binary cloud mask (1 = cloud, 0 = clear).
    tiidi : ndarray
        TIIDI values, same spatial shape as cloud_mask.
    threshold : float
        Pixels with TIIDI below this value and flagged as cloud are
        suppressed. Default −1.0 K.

    Returns
    -------
    (cleaned_mask, n_suppressed)
        The dust-suppressed mask and the count of reclassified pixels.
    """
    dust_and_cloud = (cloud_mask > 0) & (tiidi < threshold)
    n_suppressed = int(np.sum(dust_and_cloud))
    cleaned = cloud_mask.copy()
    cleaned[dust_and_cloud] = 0
    if n_suppressed > 0:
        logger.info(
            "TIIDI dust suppression: reclassified %d pixels as clear-sky "
            "(threshold=%.2f K)",
            n_suppressed,
            threshold,
        )
    return cleaned, n_suppressed


# ---------------------------------------------------------------------------
# Phase C3: Noise Filtering
# ---------------------------------------------------------------------------

def filter_noise(
    cloud_mask: np.ndarray,
    image: np.ndarray,
    saturation_fraction: float = 0.95,
    dark_fraction: float = 0.05,
) -> np.ndarray:
    """Remove cloud-mask noise from saturated/dark pixels.

    Saturated pixels (any band > saturation_fraction × band_max) and very
    dark pixels (mean across bands < dark_fraction × band_max) are forced
    to clear-sky regardless of what the segmentation model predicted.

    Parameters
    ----------
    cloud_mask : ndarray, shape (H, W)
        Binary cloud mask.
    image : ndarray, shape (C, H, W) or (H, W, C)
        Multi-band image data (pixel values in the original scale).
    saturation_fraction : float
        Fraction of per-band max above which a pixel is "saturated".
    dark_fraction : float
        Fraction of per-band max below which a pixel is "dark".

    Returns
    -------
    ndarray
        Cleaned binary mask with the same shape as cloud_mask.
    """
    # Ensure (C, H, W)
    if image.ndim == 3 and image.shape[2] < image.shape[0]:
        image = np.transpose(image, (2, 0, 1))

    cleaned = cloud_mask.copy()

    if image.ndim == 2:
        band_max = np.nanmax(image)
        if band_max > 0:
            saturated = image > saturation_fraction * band_max
            dark = image < dark_fraction * band_max
            cleaned[saturated | dark] = 0
        return cleaned

    # Multi-band: (C, H, W)
    band_max = np.nanmax(image)
    if band_max <= 0:
        return cleaned

    # Saturated: ANY band exceeds threshold
    saturated = np.any(image > saturation_fraction * band_max, axis=0)
    # Dark: MEAN across bands below threshold
    dark = np.nanmean(image, axis=0) < dark_fraction * band_max

    cleaned[saturated | dark] = 0
    return cleaned


# ---------------------------------------------------------------------------
# Phase B: Data Ingestion — torchgeo lazy loading + GridGeoSampler
# ---------------------------------------------------------------------------

def _detect_device(requested: str | None) -> str:
    """Return the best available torch device string."""
    import torch

    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_and_sample(image_path: str, grid_size: float):
    """Lazily load a COG via torchgeo and yield (sample_dict) per grid cell.

    Uses RasterDataset for memory-efficient windowed reads and
    GridGeoSampler to produce spatially aligned bounding boxes.

    Falls back to rasterio-based windowed reading if torchgeo cannot
    handle the file (e.g. single-file path issues).

    Parameters
    ----------
    image_path : str
        Path to the Cloud Optimized GeoTIFF.
    grid_size : float
        Grid cell size in CRS units (degrees for EPSG:4326).

    Yields
    ------
    dict
        Keys: "image" (Tensor C×H×W), "bbox" (BoundingBox), "crs" (CRS).
    """
    import rasterio
    import torch
    from torchgeo.datasets import RasterDataset
    from torchgeo.samplers import GridGeoSampler, Units

    abs_path = os.path.abspath(image_path)
    parent_dir = os.path.dirname(abs_path)

    # --- Build a permissive RasterDataset subclass pointing at the file ---
    filename = os.path.basename(abs_path)
    # Escape dots in filename for regex, then make it a strict match
    import re

    escaped = re.escape(filename)

    class _COGDataset(RasterDataset):
        filename_regex = escaped
        is_image = True

    try:
        dataset = _COGDataset(paths=parent_dir)
    except Exception as exc:
        raise RuntimeError(
            f"torchgeo could not index '{abs_path}'. Ensure the file is a "
            f"valid GeoTIFF with spatial reference. Original error: {exc}"
        ) from exc

    sampler = GridGeoSampler(
        dataset,
        size=grid_size,
        stride=grid_size,
        units=Units.CRS,
    )

    logger.info(
        "GridGeoSampler created: %d cells (grid_size=%.4f CRS units)",
        len(sampler),
        grid_size,
    )

    # Yield one sample at a time to keep memory low
    for query in sampler:
        sample = dataset[query]
        # torchgeo 0.9+ yields (x_slice, y_slice, t_slice) tuples
        if isinstance(query, tuple) and len(query) >= 2:
            x_sl, y_sl = query[0], query[1]
            bbox = BBox(
                minx=x_sl.start, maxx=x_sl.stop,
                miny=y_sl.start, maxy=y_sl.stop,
            )
        else:
            # Fallback for older torchgeo with BoundingBox namedtuple
            bbox = BBox(
                minx=query.minx, maxx=query.maxx,
                miny=query.miny, maxy=query.maxy,
            )
        sample["bbox"] = bbox
        sample["crs"] = dataset.crs
        yield sample


def _is_geotiff_with_crs(image_path: str) -> tuple[bool, str]:
    """Check whether *image_path* is a GeoTIFF with a valid CRS.

    Returns
    -------
    (ok, reason)
        ok is True when the file is a GeoTIFF with valid CRS.
        reason is a human-readable explanation when ok is False.
    """
    import rasterio

    try:
        with rasterio.open(image_path) as src:
            if src.driver != "GTiff":
                return False, f"Image format is '{src.driver}', not GeoTIFF."
            if src.crs is None or not src.crs.is_valid:
                return False, "GeoTIFF has no valid spatial reference (CRS)."
        return True, ""
    except rasterio.errors.RasterioIOError:
        # Not openable by rasterio at all — likely a plain image
        return False, "File is not a rasterio-readable raster (may be a standard image)."


def _convert_to_temp_geotiff(image_path: str) -> str:
    """Convert a standard image (PNG/JPEG/etc.) to a temporary GeoTIFF.

    A synthetic EPSG:4326 georeference with a 1-pixel = 1-degree
    convention (origin 0,0) is assigned so that the pipeline can
    proceed.  The caller is responsible for cleaning up the temp file.

    Returns
    -------
    str  — path to the temporary GeoTIFF.
    """
    import rasterio
    from PIL import Image
    from rasterio.crs import CRS
    from rasterio.transform import from_bounds

    img = Image.open(image_path).convert("RGB")
    arr = np.array(img)  # (H, W, 3)
    h, w = arr.shape[:2]

    # Synthetic extent: place image at (0, 0) with 1 px ≈ 1/w degree
    minx, miny = 0.0, 0.0
    maxx, maxy = w / max(w, h), h / max(w, h)
    transform = from_bounds(minx, miny, maxx, maxy, w, h)

    tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
    tmp_path = tmp.name
    tmp.close()

    with rasterio.open(
        tmp_path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=3,
        dtype="uint8",
        crs=CRS.from_epsg(4326),
        transform=transform,
    ) as dst:
        for band in range(3):
            dst.write(arr[:, :, band], band + 1)

    return tmp_path


def load_full_image_meta(image_path: str):
    """Read the full-image metadata with rasterio (shape, transform, CRS).

    Returns
    -------
    dict with keys: width, height, count (bands), crs, transform, nodata, dtype
    """
    import rasterio

    with rasterio.open(image_path) as src:
        return {
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "crs": src.crs,
            "transform": src.transform,
            "bounds": src.bounds,
            "nodata": src.nodata,
            "dtype": src.dtypes[0],
        }


# ---------------------------------------------------------------------------
# Phase C1/C2: SAM 2.1 Initialization + Per-Patch Cloud Segmentation
# ---------------------------------------------------------------------------

def init_sam_model(device: str):
    """Initialize LangSAM with the SAM 2.1 (hiera-large) backbone.

    Returns the LangSAM instance. On OOM during model loading the error
    propagates with a clear message.
    """
    import torch
    from samgeo.text_sam import LangSAM

    logger.info("Initializing LangSAM (sam2-hiera-large) on device=%s ...", device)
    try:
        sam = LangSAM(model_type="sam2-hiera-large")
    except torch.cuda.OutOfMemoryError:
        logger.error(
            "GPU out of memory while loading SAM 2.1. "
            "Try --device cpu or a smaller --grid-size."
        )
        raise
    logger.info("LangSAM ready.")
    return sam


# Cloud segmentation prompt — exact wording from the requirements
_CLOUD_PROMPT = "segment all atmospheric clouds, exclude terrestrial dust and smoke"


def segment_clouds_patch(
    sam,
    image_tensor,
    bbox,
    crs,
    rgb_bands: tuple[int, int, int],
    box_threshold: float,
    text_threshold: float,
    meta: dict,
) -> np.ndarray:
    """Run zero-shot cloud segmentation on a single grid patch.

    Converts the torchgeo tensor to a temporary GeoTIFF, calls LangSAM's
    predict(), and returns a binary mask (1 = cloud, 0 = clear).

    On OOM the patch is logged and an all-zero mask is returned so that
    the pipeline can continue with partial results.

    Parameters
    ----------
    sam : LangSAM
        Initialised LangSAM model.
    image_tensor : Tensor
        Patch tensor of shape (C, H, W).
    bbox : BoundingBox
        Spatial bounding box of this patch.
    crs : CRS
        Coordinate reference system.
    rgb_bands : tuple of 3 ints
        1-based band indices to use as R, G, B.
    box_threshold : float
        GroundingDINO box confidence threshold.
    text_threshold : float
        GroundingDINO text association threshold.
    meta : dict
        Full-image metadata from load_full_image_meta().

    Returns
    -------
    ndarray shape (H, W), dtype uint8, values 0 or 1.
    """
    import rasterio
    import torch
    from rasterio.transform import from_bounds

    img = image_tensor.numpy() if isinstance(image_tensor, torch.Tensor) else image_tensor
    # img shape: (C, H, W)
    h, w = img.shape[-2], img.shape[-1]

    # Extract RGB bands (convert 1-based → 0-based indices)
    r_idx, g_idx, b_idx = [b - 1 for b in rgb_bands]
    max_band = img.shape[0]
    for idx in (r_idx, g_idx, b_idx):
        if idx < 0 or idx >= max_band:
            logger.warning(
                "RGB band index %d out of range (image has %d bands). "
                "Returning empty mask for this patch.",
                idx + 1,
                max_band,
            )
            return np.zeros((h, w), dtype=np.uint8)

    rgb = np.stack([img[r_idx], img[g_idx], img[b_idx]], axis=0)  # (3, H, W)

    # Normalise to uint8 for LangSAM (it expects a standard image)
    rgb_f = rgb.astype(np.float64)
    rmin, rmax = np.nanmin(rgb_f), np.nanmax(rgb_f)
    if rmax - rmin > 0:
        rgb_u8 = ((rgb_f - rmin) / (rmax - rmin) * 255).astype(np.uint8)
    else:
        return np.zeros((h, w), dtype=np.uint8)

    # Build a georeferenced transform for this patch
    patch_transform = from_bounds(bbox.minx, bbox.miny, bbox.maxx, bbox.maxy, w, h)

    # Write temporary GeoTIFF for LangSAM
    tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
    tmp_path = tmp.name
    tmp.close()
    try:
        with rasterio.open(
            tmp_path,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=3,
            dtype="uint8",
            crs=crs,
            transform=patch_transform,
        ) as dst:
            for i in range(3):
                dst.write(rgb_u8[i], i + 1)

        # Run LangSAM prediction
        try:
            sam.predict(
                image=tmp_path,
                text_prompt=_CLOUD_PROMPT,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                return_results=False,
            )
        except torch.cuda.OutOfMemoryError:
            logger.warning(
                "OOM on patch bbox=(%.4f,%.4f)-(%.4f,%.4f). "
                "Returning empty mask for this patch.",
                bbox.minx,
                bbox.miny,
                bbox.maxx,
                bbox.maxy,
            )
            return np.zeros((h, w), dtype=np.uint8)
        except Exception as exc:
            logger.warning(
                "SAM prediction failed for patch bbox=(%.4f,%.4f)-(%.4f,%.4f): %s. "
                "Returning empty mask.",
                bbox.minx,
                bbox.miny,
                bbox.maxx,
                bbox.maxy,
                exc,
            )
            return np.zeros((h, w), dtype=np.uint8)

        # Extract prediction masks from LangSAM
        # sam.prediction stores masks after predict()
        masks = getattr(sam, "prediction", None)
        if masks is None:
            masks = getattr(sam, "masks", None)

        if masks is None or (hasattr(masks, "__len__") and len(masks) == 0):
            # No clouds detected in this patch
            return np.zeros((h, w), dtype=np.uint8)

        # Combine all detected masks into a single binary mask
        if isinstance(masks, torch.Tensor):
            masks = masks.cpu().numpy()
        if isinstance(masks, np.ndarray):
            if masks.ndim == 4:
                # (N, 1, H, W) → (N, H, W)
                masks = masks.squeeze(1)
            if masks.ndim == 3:
                combined = np.any(masks > 0, axis=0).astype(np.uint8)
            else:
                combined = (masks > 0).astype(np.uint8)
        else:
            combined = np.zeros((h, w), dtype=np.uint8)

        return combined

    finally:
        # Clean up temporary file
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Phase C4: Stitch per-patch masks into full-image mask
# ---------------------------------------------------------------------------

def stitch_masks(
    patches: list[tuple[np.ndarray, object]],
    meta: dict,
) -> np.ndarray:
    """Combine per-patch binary masks into a single full-image mask.

    Uses rasterio window/transform mapping so that each patch lands at
    the correct pixel coordinates regardless of CRS or grid alignment.

    Parameters
    ----------
    patches : list of (mask_2d, bbox)
        Each bbox has minx/miny/maxx/maxy in CRS coordinates.
    meta : dict
        Full-image metadata from load_full_image_meta().

    Returns
    -------
    ndarray, shape (meta['height'], meta['width']), dtype uint8
    """
    from rasterio.transform import rowcol

    full_mask = np.zeros((meta["height"], meta["width"]), dtype=np.uint8)
    transform = meta["transform"]

    for mask, bbox in patches:
        if mask.size == 0:
            continue
        # Map the patch bbox corners to pixel coordinates in the full image
        row_min, col_min = rowcol(transform, bbox.minx, bbox.maxy)
        row_max, col_max = rowcol(transform, bbox.maxx, bbox.miny)

        # Clamp to image bounds
        row_min = max(0, min(int(row_min), meta["height"]))
        row_max = max(0, min(int(row_max), meta["height"]))
        col_min = max(0, min(int(col_min), meta["width"]))
        col_max = max(0, min(int(col_max), meta["width"]))

        if row_min >= row_max or col_min >= col_max:
            continue

        target_h = row_max - row_min
        target_w = col_max - col_min

        # Resize patch mask to match target window (nearest-neighbour)
        from PIL import Image

        patch_pil = Image.fromarray(mask)
        patch_resized = np.array(
            patch_pil.resize((target_w, target_h), Image.NEAREST)
        )

        # Max-merge (for any overlapping regions)
        full_mask[row_min:row_max, col_min:col_max] = np.maximum(
            full_mask[row_min:row_max, col_min:col_max],
            patch_resized,
        )

    return full_mask


# ---------------------------------------------------------------------------
# Phase E3: Output Writers
# ---------------------------------------------------------------------------

def save_cloud_mask_geotiff(
    mask: np.ndarray,
    output_path: str,
    meta: dict,
) -> None:
    """Save the binary cloud mask as a single-band GeoTIFF."""
    import rasterio

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=meta["height"],
        width=meta["width"],
        count=1,
        dtype="uint8",
        crs=meta["crs"],
        transform=meta["transform"],
        compress="deflate",
    ) as dst:
        dst.write(mask, 1)
    logger.info("Cloud mask saved to %s", output_path)


def save_results_json(
    output_path: str,
    cfc: float,
    okta: int,
    image_path: str,
    grid_size: float,
    tiidi_applied: bool,
    dust_pixels_suppressed: int,
) -> None:
    """Write pipeline results to a JSON file."""
    results = {
        "cfc_percent": round(cfc, 4),
        "okta": okta,
        "image_path": os.path.abspath(image_path),
        "grid_size": grid_size,
        "tiidi_applied": tiidi_applied,
        "dust_pixels_suppressed": dust_pixels_suppressed,
    }
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results JSON saved to %s", output_path)


# ---------------------------------------------------------------------------
# Phase E4: Main Orchestration
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Estimate cloud cover in Okta from a satellite GeoTIFF using "
            "SAM 2.1 zero-shot segmentation and WMO Code 2700 conversion."
        ),
    )
    p.add_argument(
        "image_path",
        help=(
            "Path to a satellite image. GeoTIFF with CRS is recommended. "
            "Standard formats (PNG, JPEG, …) are accepted but a synthetic "
            "georeference will be assigned and spatial metadata will be "
            "meaningless."
        ),
    )
    p.add_argument(
        "--grid-size",
        type=float,
        default=0.01,
        help=(
            "Grid cell size in CRS units (degrees for EPSG:4326). "
            "Smaller → finer patches, more memory. Default: 0.01 (~1 km)."
        ),
    )
    p.add_argument(
        "--rgb-bands",
        type=int,
        nargs=3,
        default=[1, 2, 3],
        metavar=("R", "G", "B"),
        help="1-based band indices for visible RGB channels. Default: 1 2 3.",
    )
    p.add_argument(
        "--tir-bands",
        type=int,
        nargs=3,
        default=None,
        metavar=("B87", "B108", "B120"),
        help=(
            "1-based band indices for TIR 8.7µm, 10.8µm, 12.0µm channels. "
            "Required for TIIDI dust suppression. Omit to skip."
        ),
    )
    p.add_argument(
        "--output-mask",
        default=None,
        help="Path to write the cloud mask as a single-band GeoTIFF.",
    )
    p.add_argument(
        "--output-json",
        default=None,
        help="Path to write the results as a JSON file.",
    )
    p.add_argument(
        "--box-threshold",
        type=float,
        default=0.24,
        help="GroundingDINO box confidence threshold (0–1). Default: 0.24.",
    )
    p.add_argument(
        "--text-threshold",
        type=float,
        default=0.24,
        help="GroundingDINO text association threshold (0–1). Default: 0.24.",
    )
    p.add_argument(
        "--tiidi-threshold",
        type=float,
        default=-1.0,
        help=(
            "TIIDI dust suppression threshold in Kelvin. Pixels with "
            "TIIDI < this value AND flagged as cloud are reclassified as "
            "clear-sky. Default: -1.0 K."
        ),
    )
    p.add_argument(
        "--device",
        default=None,
        choices=["cuda", "cpu", "mps"],
        help="Force compute device. Default: auto-detect (cuda → mps → cpu).",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    image_path: str = args.image_path
    original_image_path: str = image_path

    # ------------------------------------------------------------------
    # Validate input
    # ------------------------------------------------------------------
    if not os.path.isfile(image_path):
        logger.error("Input file not found: %s", image_path)
        sys.exit(1)

    device = _detect_device(args.device)
    logger.info("Device: %s", device)

    # ------------------------------------------------------------------
    # Step 0: Handle non-GeoTIFF / missing-CRS inputs
    # ------------------------------------------------------------------
    temp_geotiff: str | None = None
    is_geo, reason = _is_geotiff_with_crs(image_path)
    if not is_geo:
        _warn_color(
            f"{reason} A synthetic georeference (EPSG:4326) will be "
            f"assigned. Spatial coordinates in outputs are meaningless."
        )
        try:
            temp_geotiff = _convert_to_temp_geotiff(image_path)
            image_path = temp_geotiff
            logger.info("Converted to temporary GeoTIFF: %s", temp_geotiff)
        except Exception as exc:
            logger.error(
                "Could not convert '%s' to GeoTIFF: %s", image_path, exc
            )
            sys.exit(1)

    # ------------------------------------------------------------------
    # Step 1: Read full-image metadata
    # ------------------------------------------------------------------
    try:
        meta = load_full_image_meta(image_path)
    except Exception as exc:
        logger.error(
            "Failed to read image metadata: %s", exc,
        )
        sys.exit(1)

    logger.info(
        "Image: %dx%d, %d bands, CRS=%s",
        meta["width"],
        meta["height"],
        meta["count"],
        meta["crs"],
    )

    # ------------------------------------------------------------------
    # Step 2: Initialize SAM 2.1
    # ------------------------------------------------------------------
    try:
        sam = init_sam_model(device)
    except Exception as exc:
        logger.error("Could not initialize SAM model: %s", exc)
        sys.exit(1)

    # ------------------------------------------------------------------
    # Step 3: Iterate grid patches → segment → filter → collect
    # ------------------------------------------------------------------
    patches: list[tuple[np.ndarray, object]] = []
    patch_count = 0
    rgb_bands = tuple(args.rgb_bands)

    try:
        for sample in load_and_sample(image_path, args.grid_size):
            patch_count += 1
            image_tensor = sample["image"]
            bbox = sample["bbox"]
            crs = sample["crs"]

            logger.info(
                "Processing patch %d — bbox=(%.4f,%.4f)-(%.4f,%.4f)",
                patch_count,
                bbox.minx,
                bbox.miny,
                bbox.maxx,
                bbox.maxy,
            )

            # C2: Zero-shot cloud segmentation
            mask = segment_clouds_patch(
                sam=sam,
                image_tensor=image_tensor,
                bbox=bbox,
                crs=crs,
                rgb_bands=rgb_bands,
                box_threshold=args.box_threshold,
                text_threshold=args.text_threshold,
                meta=meta,
            )

            # C3: Noise filtering
            img_np = (
                image_tensor.numpy()
                if hasattr(image_tensor, "numpy")
                else np.array(image_tensor)
            )
            mask = filter_noise(mask, img_np)

            patches.append((mask, bbox))

    except RuntimeError as exc:
        if "spatial reference" in str(exc).lower() or "crs" in str(exc).lower():
            logger.error(
                "The input GeoTIFF lacks a valid spatial reference (CRS). "
                "Please ensure the file is georeferenced. Error: %s",
                exc,
            )
            sys.exit(1)
        raise

    if patch_count == 0:
        logger.error(
            "No grid patches were generated. Check --grid-size "
            "(currently %.4f) relative to the image extent.",
            args.grid_size,
        )
        sys.exit(1)

    logger.info("Processed %d patches total.", patch_count)

    # ------------------------------------------------------------------
    # Step 4: Stitch patches into full-image mask
    # ------------------------------------------------------------------
    full_mask = stitch_masks(patches, meta)

    # ------------------------------------------------------------------
    # Step 5: TIIDI dust suppression (if TIR bands provided)
    # ------------------------------------------------------------------
    tiidi_applied = False
    dust_suppressed = 0

    if args.tir_bands is not None:
        import rasterio

        b87_idx, b108_idx, b120_idx = [b - 1 for b in args.tir_bands]
        try:
            with rasterio.open(image_path) as src:
                bt_87 = src.read(b87_idx + 1).astype(np.float64)
                bt_108 = src.read(b108_idx + 1).astype(np.float64)
                bt_120 = src.read(b120_idx + 1).astype(np.float64)

            tiidi = compute_tiidi(bt_87, bt_108, bt_120)
            full_mask, dust_suppressed = suppress_dust(
                full_mask, tiidi, threshold=args.tiidi_threshold
            )
            tiidi_applied = True
        except Exception as exc:
            logger.warning(
                "TIIDI computation failed (TIR bands may be out of range "
                "or unreadable): %s. Skipping dust suppression.",
                exc,
            )
    else:
        logger.info(
            "No --tir-bands provided. Skipping TIIDI dust suppression."
        )

    # ------------------------------------------------------------------
    # Step 6: Calculate CFC and Okta
    # ------------------------------------------------------------------
    cfc = calculate_cfc(full_mask)
    okta = cfc_to_okta(cfc)

    # ------------------------------------------------------------------
    # Step 7: Outputs
    # ------------------------------------------------------------------
    print(f"\nCloud Fractional Cover: {cfc:.2f}% → {okta} Okta(s)\n")

    if args.output_mask:
        save_cloud_mask_geotiff(full_mask, args.output_mask, meta)

    if args.output_json:
        save_results_json(
            output_path=args.output_json,
            cfc=cfc,
            okta=okta,
            image_path=original_image_path,
            grid_size=args.grid_size,
            tiidi_applied=tiidi_applied,
            dust_pixels_suppressed=dust_suppressed,
        )

    # Clean up temporary GeoTIFF if one was created
    if temp_geotiff is not None:
        try:
            os.unlink(temp_geotiff)
        except OSError:
            pass


if __name__ == "__main__":
    _temp_cleanup: str | None = None
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(130)
