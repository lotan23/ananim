Here is a high-level architectural plan for implementing a complete cloud Okta estimation pipeline without the need to retrain or fine-tune any underlying foundation models. 

**Phase 1: Data Ingestion and Geospatial Alignment**
The first step is to automatically ingest and align the raw multimodal satellite data (both visible/NIR reflectance and Thermal Infrared Brightness Temperatures).
*   **Framework Integration:** Utilize the **TorchGeo** library to lazily load massive satellite files directly from Cloud Optimized GeoTIFFs (COGs) without overloading your memory.
*   **Grid Extraction:** Deploy TorchGeo's `GridGeoSampler` to automatically extract spatially aligned bounding boxes across your target region. Spatial grids of approximately 0.05° (or up to 10 km x 10 km) provide a robust area to calculate cloud percentages.
*   **Normalization:** TorchGeo will automatically handle the complex reprojections and normalize the raw thermal bands into physical Kelvin units.

**Phase 2: Deep Feature Extraction and Segmentation (No Retraining)**
To generate your initial cloud probability masks without fine-tuning a massive foundation model, you can implement one of two pathways:
*   **Option A: Zero-Shot Prompting (Meta's SAM 3):** Using the **SamGeo** library, pass the prepared tensor grid into the SAM 3 vision-language detector. You can programmatically inject a text prompt such as **"segment all atmospheric clouds, exclude terrestrial dust and smoke"**. SAM 3 will generate highly precise object masks isolating clouds from land features instantly, requiring zero local training.
*   **Option B: Pre-Computed Embeddings (Google AlphaEarth):** Alternatively, you can use Google's AlphaEarth Foundations to assimilate the satellite data and output rich, 64-dimensional pre-computed environmental "embeddings" at a 10-meter resolution. You can then plug these embeddings directly into a **lightweight, traditional machine learning classifier** (such as LightGBM or a Random Forest) to achieve high-accuracy segmentation without needing to fine-tune massive parameter weights.
*   **Noise Filtering:** Regardless of the option chosen, apply simple thresholding arrays to filter out saturated pixels, dark areas, and general noise to finalize a binary cloud mask.

**Phase 3: Physics-Based Post-Processing and Dust Suppression**
Deep learning models can be fooled by atmospheric anomalies, so deterministic post-processing is mandatory, particularly in regions like the Mediterranean where Saharan dust mimics clouds.
*   **Calculate TIIDI:** Implement a parallel sub-routine that calculates the **Thermal Infrared Integrated Dust Index (TIIDI)** using the raw 8.7, 10.8, and 12.0 µm TIR bands.
*   **Anomaly Suppression:** Identify pixels that the model initially flagged as clouds but possess severe TIIDI silicate signatures or specific Ångström exponents. Actively suppress these pixels and reclassify them as clear-sky to prevent massive Okta inflation during dust storms.

**Phase 4: Spatial Aggregation and WMO Okta Conversion**
With a clean, dust-suppressed binary cloud mask, you must translate the pixel data into discrete meteorological units.
*   **Calculate Cloud Fractional Cover (CFC):** Calculate the absolute percentage of cloudy pixels within the specific bounding box/grid cell.
*   **Apply the Non-Linear WMO Step Function:** Transform the continuous CFC percentage using the strict **WMO Code 2700 Okta conversion logic**. You must use a piecewise step function rather than a simple linear multiplier. 
    *   A CFC of exactly 0% maps to 0 Okta.
    *   If the CFC evaluates to even a minute 0.5%, it must immediately trigger a boundary condition and be assigned 1 Okta.
    *   Standard coverage applies a 12.5% bin (e.g., a 45% CFC assigns 4 Oktas).
    *   An almost completely overcast sky (e.g., 99.5% CFC) must be mathematically forced down to 7 Oktas, as 8 Oktas is strictly reserved for absolute 100% coverage.