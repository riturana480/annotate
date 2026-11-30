# References

Check every entry against the original before submitting. Versions match `backend/requirements.txt` and `frontend/package.json`.

## Models
- **SAM 3.** N. Carion et al., "SAM 3: Segment Anything with Concepts," arXiv:2511.16719, 2025. Weights: https://huggingface.co/facebook/sam3 (SAM License, gated).
- **SAM 2 / 2.1.** N. Ravi et al., "SAM 2: Segment Anything in Images and Videos," arXiv:2408.00714, 2024. Apache-2.0.
- **SAM.** A. Kirillov et al., "Segment Anything," ICCV 2023, arXiv:2304.02643. (Multi-mask output for ambiguous single clicks.)
- **YOLOE.** A. Wang et al., "YOLOE: Real-Time Seeing Anything," ICCV 2025, arXiv:2503.07465. YOLOE-26 checkpoints from Ultralytics.
- **YOLO26 and the Ultralytics library.** G. Jocher, J. Qiu et al., Ultralytics YOLO, v8.4.218, 2026. https://github.com/ultralytics/ultralytics, AGPL-3.0.
- **MobileCLIP** (YOLOE's text encoder). P. K. A. Vasu et al., "MobileCLIP: Fast Image-Text Models through Multi-Modal Reinforced Training," CVPR 2024. (YOLOE-26 uses the MobileCLIP2 variant.)

## Data
- **TACO.** P. F. Proença and P. Simões, "TACO: Trash Annotations in Context for Litter Detection," arXiv:2003.06975, 2020. Dataset v1.0, Zenodo, doi:10.5281/zenodo.3587843, CC BY 4.0.
- **COCO format and metrics.** T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," ECCV 2014, arXiv:1405.0312. pycocotools 2.0.

## Methods
- **Active learning (uncertainty sampling).** B. Settles, "Active Learning Literature Survey," Computer Sciences Technical Report 1648, University of Wisconsin–Madison, 2009.
- **Robot-user click protocol / NoC metric.** N. Xu et al., "Deep Interactive Object Selection," CVPR 2016. K. Sofiiuk, I. Petrov, A. Konushin, "Reviving Iterative Training with Mask Guidance for Interactive Segmentation," ICIP 2022, arXiv:2102.06583.
- **GrabCut** (CPU fallback). C. Rother, V. Kolmogorov, A. Blake, "GrabCut: Interactive Foreground Extraction using Iterated Graph Cuts," ACM TOG (SIGGRAPH) 23(3), 2004.
- **Polygon simplification.** D. H. Douglas and T. K. Peucker, "Algorithms for the reduction of the number of points required to represent a digitized line or its caricature," Cartographica 10(2), 1973.
- **Efficient box annotation (related work).** D. P. Papadopoulos et al., "Extreme Clicking for Efficient Object Annotation," ICCV 2017.
- **Wilcoxon signed-rank test.** F. Wilcoxon, "Individual Comparisons by Ranking Methods," Biometrics Bulletin 1(6), 1945.

## Software
FastAPI, SQLAlchemy 2, PostgreSQL 16, Uvicorn, Pydantic 2, PyTorch, OpenCV, NumPy, SciPy, Pillow, pycocotools, matplotlib (backend and evaluation). React 18, react-konva / Konva 9, React Router 6, Vite 5, TypeScript 5, Public Sans font via @fontsource (frontend). Docker Compose.
