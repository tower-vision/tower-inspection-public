[![Tower Vision · 3D mapping of coating loss on telecom towers. Camera positions surround the reconstructed point cloud of tower T02.](docs/assets/portada.png)](report/main.pdf)

<p align="center">
  <a href="README.md">Español</a> ·
  <a href="report/main.pdf"><strong>Report&nbsp;(PDF,&nbsp;Spanish)</strong></a> ·
  <a href="expo/Poster%20TPF%20Vision%20Artificial%20A1.pdf">A1&nbsp;poster</a> ·
  <a href="#local-demo">Try&nbsp;the&nbsp;demo</a> ·
  <a href="notebooks/">Notebooks</a> ·
  <a href="docs/reproduccion.md">Technical&nbsp;guide&nbsp;(Spanish)</a>
</p>

A drone photographs a telecom tower from hundreds of angles. If the same patch of missing paint appears in five photos, how do we avoid counting it five times?

**Tower Vision** combines point detection and 3D reconstruction to map those observations onto a single structure. On a held-out tower, the report identifies **798 locations** that appeared in at least two photos. The map helps prioritize human review. Each location still needs verification.

## From photos to a 3D map

[![Drone photo, segmentation mask, overlapping crops, predicted centers, reconstruction and 3D fusion](docs/assets/pipeline.png)](expo/Poster%20TPF%20Vision%20Artificial%20A1.pdf)

- **[2D localization](notebooks/04_center_voting.ipynb).** We trained [YOLO26M](notebooks/02_segmentacion.ipynb) on manually reviewed SAM 3 masks. A ResNet-18 with a feature pyramid network uses center voting to locate potential defects in [1024 × 1024 crops](notebooks/03_recortes.ipynb).
- **[3D reconstruction](notebooks/05_reconstruccion.ipynb).** COLMAP estimates camera poses and reconstructs the tower from the flight imagery. Removing the surroundings leaves 946,972 points.
- **[Multi-view fusion](notebooks/06_fusion.ipynb).** We cast a ray from each camera through each detection into the point cloud, cluster nearby intersections and count the distinct views supporting each location.

<details>
<summary>See how the detector combines votes on a real crop</summary>

![Input crop, heatmap, individual cell votes and merged predictions](docs/assets/center-voting.jpg)

Each grid cell predicts the center of a potential defect. The detector merges votes that point to nearly the same location.

</details>

## Results on a new tower

We split [608 detection photos](notebooks/01_datos.ipynb) by tower so that near-duplicate views of the same tower stayed together. We held out T02 for the final evaluation. Reconstruction also uses panoramic shots.

| Stage | Result on T02 |
|---|---|
| Segmentation | 0.71 mean IoU and 0.648 mAP50–95 |
| Detection on 167 photos | 22.7% precision, 27.6% recall and 24.9% F1 |
| Reconstruction | 443 of 443 photos registered with a mean reprojection error of 1.15 px |
| Fusion | 14,254 detections → 10,087 tower intersections → 2,475 clusters → **798 with at least two views** |

**What happens when we require a second view?** In the [report’s 3D evaluation](report/main.pdf), precision rose from 28% to 44%, while recall fell from 39% to 19%. Some bolts fooled the detector from several angles, and some patches of missing paint were only visible in one photo.

We derived the 3D reference from image annotations. Only 53 of the 167 test photos had been manually reviewed. There was no field verification.

## Local demo

1. [Download the project ZIP](https://github.com/tower-vision/tower-inspection-public/archive/refs/heads/main.zip) and extract it.
2. Open **`expo/index.html`** in a desktop browser with WebGL.
3. Choose **Empezar el recorrido** to follow one detection through to the 3D map. Choose **Realizar inferencia** to inspect heatmaps and votes for ten flight photos.

The demo runs offline. Predictions are precomputed, so you can explore the results without installing Python or downloading model weights or the private dataset. The interface is in Spanish.

<details>
<summary>Run from the terminal with Git and Python 3</summary>

```sh
git clone --depth 1 https://github.com/tower-vision/tower-inspection-public.git
cd tower-inspection-public
python3 -m http.server 8179 --bind 127.0.0.1 --directory expo
```

Open <http://127.0.0.1:8179/>. Press `Ctrl+C` to stop the server.

</details>

The demo uses the [final detector](scripts/expo/detector.py). Rerunning inference on Apple Silicon yielded **800 locations** with at least two views, compared with **798** in the [report](report/main.pdf). The poster retains the 494 locations from the original exhibition run. See the [technical guide in Spanish](docs/reproduccion.md) for setup, data access and experiments.

Original photos, reviewed masks and annotation files are distributed through a [private dataset](docs/reproduccion.md#anotaciones-privadas). The demo includes sample visuals and model predictions.

## Team

[Agustín Patruno Carranza](https://github.com/agustinpatruno) · [Catalina Hirsch](https://github.com/catahirsch) · [Mathias Kneipp](https://github.com/mathikneipp)

Final project for **Computer Vision (I308)** · School of Engineering · Universidad de San Andrés · 2026

[Cite this project](CITATION.cff) · [Contributing and running tests](CONTRIBUTING.md)

## Terms of use

© 2026 Agustín Patruno Carranza, Catalina Hirsch and Mathias Kneipp. All rights reserved.

You may view the code and documentation, download or clone the repository, and run the demo locally for personal evaluation. Modifying, redistributing or commercially using the team's work requires prior written permission. Third-party materials retain their own terms. See the [full terms](LICENSE).
