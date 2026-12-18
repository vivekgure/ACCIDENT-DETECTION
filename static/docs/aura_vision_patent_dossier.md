# AURA-VISION — Technical Patent Research, Mathematical Formulations & Indian Patent Specification Draft

> [!IMPORTANT]
> **Integrity Notice:** This document strictly separates **(1) established computer vision algorithms**, **(2) the actual implemented AURA-VISION codebase**, **(3) directly measured local benchmark results**, and **(4) illustrative worked examples / proposed experimental evaluations**. No experimental accuracy figures, external dataset benchmarks, or guaranteed patent grants are fabricated.

---

## 1. System Architecture Overview (Implemented vs. Proposed)

### 1.1 Existing Implemented Pipeline
1. **Video Ingestion (`app.py`, `static/js/browser_ai.js`):** Accepts CCTV/recorded video files (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`), live webcam streams, or sample traffic clips, normalized to $\le 960 \times 540$ preserving aspect ratio.
2. **Object Detection (`detector.py`, `config.py`):** Runs lightweight **YOLOv8n** (`yolov8n.pt`, 6.2 MB) at configurable input resolution ($640\text{ px}$ default; $480\text{ px}$ and $384\text{ px}$ performance modes) with NVIDIA CUDA FP16 acceleration and automatic CPU fallback. Detects COCO road-user classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`) and dynamically maps custom-trained classes (`scooter`, `auto_rickshaw`, `three_wheeler`) via `ROAD_USER_ALIASES`. Includes post-NMS same-class duplicate suppression (`DUPLICATE_CLASS_IOU_THRESHOLD = 0.72`).
3. **Multi-Object Tracking & Kinematics (`tracker.py`):** Integrates Ultralytics **ByteTrack** (`bytetrack.yaml`) with `VehicleState` to maintain persistent track IDs (`MIN_HITS = 2`, `MAX_TRACK_AGE = 30`), exponential moving average (EMA) speed, acceleration/deceleration shockwaves, heading angles ($0^\circ - 360^\circ$), and centroid history trails.
4. **Decoupled 4-Tier Accident Validation (`accident_detector.py`):** Evaluates pairwise interactions and single-vehicle spin/stoppage anomalies using spatial-kinematic gating and multi-frame temporal persistence ($N \ge 3$ consecutive anomaly frames) to classify traffic into:
   - `NORMAL_TRAFFIC` ($R < 35\%$)
   - `COLLISION_RISK` ($35\% \le R < 60\%$)
   - `SUSPECTED_ACCIDENT` ($60\% \le R < 80\%$, or initial frame before $N=3$)
   - `CONFIRMED_ACCIDENT` ($R \ge 80\%$ sustained for $N \ge 3$ frames)
5. **Output & Reporting (`app.py`, `templates/index.html`, `static/js/patent_portal.js`):** MJPEG live stream, annotated incident snapshots (`accident_events/`), persistent `events_log.json`, JSON/CSV exports, and the interactive **Metrics & Patent Calculator Portal**.

### 1.2 System Architecture Diagram

```mermaid
flowchart LR
    A["CCTV / Webcam / Recorded Video"] --> B["Frame Preprocessor (<= 960x540)"]
    B --> C["YOLOv8n Detector (640 / 480 / 384 px, CUDA FP16 / CPU Fallback)"]
    C --> D["Same-Class Duplicate Suppression (IoU >= 0.72)"]
    D --> E["ByteTrack Multi-Object Tracker (Persistent IDs)"]
    E --> F["VehicleState Kinematics (dx, dy, v, a, heading, stoppage)"]
    F --> G["False-Positive Filters (Rider-Vehicle & Parallel Traffic Queue)"]
    G --> H["4-Factor Risk Fusion (IoU, Decel, Angle, Stoppage)"]
    H --> I["Multi-Frame Temporal Validator (N >= 3 Consecutive Frames)"]
    I --> J{"4-Tier Decision"}
    J -->|"< 35%"| K["NORMAL_TRAFFIC"]
    J -->|"35 - 59%"| L["COLLISION_RISK"]
    J -->|"60 - 79% or N < 3"| M["SUSPECTED_ACCIDENT"]
    J -->|">= 80% and N >= 3"| N["CONFIRMED_ACCIDENT + Snapshot + JSON/CSV"]
```

---

## 2. Mathematical Formulations & Step-by-Step Calculations

> You can compute custom values and export tables interactively in the live **[AURA-VISION Patent & Metrics Portal](https://accident-detection-psi.vercel.app/#patent-portal)** (or locally at `http://127.0.0.1:5000/#patent-portal`).

### A. Frame Processing Time
$$T_f = \frac{1}{FPS}$$
- **Variables:**
  - $FPS$: Effective frames processed per second ($\text{frames/s}$).
  - $T_f$: Processing time budget per frame ($\text{s}$ or $\text{ms}$).
- **Measured Calculation (YOLOv8n, `640 px`, CPU on `accident_scenario.mp4`):**
  - Measured throughput: $FPS = 27.6\text{ frames/s}$ (mean inference latency $36.3\text{ ms}$).
  - $T_f = \frac{1}{27.6} = 0.03623\text{ s} \approx \mathbf{36.23\text{ ms}}$.
  - At `384 px` performance mode ($FPS = 47.4$): $T_f = \frac{1}{47.4} = \mathbf{21.10\text{ ms}}$.

### B. Vehicle Displacement
$$\Delta x = x_t - x_{t-1}, \qquad \Delta y = y_t - y_{t-1}, \qquad \|\Delta \mathbf{p}_t\| = \sqrt{\Delta x^2 + \Delta y^2}$$
- **Variables:**
  - $(x_{t-1}, y_{t-1}), (x_t, y_t)$: Bounding-box centroid pixel coordinates in consecutive frames $t-1$ and $t$ ($\text{px}$).
  - $\Delta x, \Delta y$: Horizontal and vertical pixel displacements ($\text{px}$).
- **Example Calculation:**
  - Given centroid $(x_{t-1}, y_{t-1}) = (446, 270)\text{ px}$ moving to $(x_t, y_t) = (461, 268)\text{ px}$:
  - $\Delta x = 461 - 446 = \mathbf{+15.0\text{ px}}$
  - $\Delta y = 268 - 270 = \mathbf{-2.0\text{ px}}$
  - $\|\Delta \mathbf{p}_t\| = \sqrt{15^2 + (-2)^2} = \sqrt{229} = \mathbf{15.13\text{ px}}$.

### C. Vehicle Velocity
$$v_x = \frac{x_t - x_{t-1}}{\Delta t}, \qquad v_y = \frac{y_t - y_{t-1}}{\Delta t}, \qquad |\mathbf{v}_t| = \sqrt{v_x^2 + v_y^2}$$
- **Variables:**
  - $\Delta t = \frac{1}{FPS_{\text{stream}}}$: Inter-frame time interval ($\text{s}$). Note: When `PIXELS_PER_METER` is `None` (uncalibrated CCTV), AURA-VISION explicitly reports speed in $\text{px/s}$ (or $\text{px/frame}$) to avoid misleading `km/h` estimates; when camera calibration $k$ ($\text{px/m}$) is supplied, $|\mathbf{v}_{\text{km/h}}| = \frac{|\mathbf{v}|}{k} \times 3.6$.
- **Example Calculation (at $24\text{ FPS}$, $\Delta t = \frac{1}{24} = 0.04167\text{ s}$):**
  - $v_x = \frac{15.0}{0.04167} = \mathbf{360.0\text{ px/s}}$
  - $v_y = \frac{-2.0}{0.04167} = \mathbf{-48.0\text{ px/s}}$
  - $|\mathbf{v}_t| = \sqrt{360^2 + (-48)^2} = \mathbf{363.2\text{ px/s}}$.
- **Observed Collision Telemetry (`sample_data/demo_telemetry.json`, `sample_accident`, Track #1):**
  - At Frame 34 ($t = 1.38\text{ s}$): $|\mathbf{v}_{34}| = 1026\text{ px/s}$.
  - At Frame 36 ($t = 1.46\text{ s}$): $|\mathbf{v}_{36}| = 386\text{ px/s}$.

### D. Vehicle Acceleration (Deceleration Shockwave)
$$a = \frac{v_t - v_{t-1}}{\Delta t}$$
- **Physical Role in Accident Detection:** In normal braking, deceleration occurs smoothly across many frames; in a physical collision, kinetic energy dissipates within $1\text{–}3$ frames, producing a steep negative acceleration spike ($a \ll 0$). In `tracker.py`, AURA-VISION computes EMA-smoothed deceleration `smoothed_deceleration` ($\text{px/frame}^2$) and requires `max_smoothed_decel > 2.5 px/frame` paired with spatial proximity/overlap before scoring impact deceleration.
- **Measured Telemetry Example (`sample_accident`, Track #1 across Frame 34 $\rightarrow$ Frame 36, $\Delta t_{\text{2 frames}} = \frac{2}{24} = 0.0833\text{ s}$):**
  - $v_{34} = 1026\text{ px/s}$, $v_{36} = 386\text{ px/s}$
  - $a = \frac{386 - 1026}{0.0833} = \mathbf{-7680\text{ px/s}^2}$ (equivalent to $-13.3\text{ px/frame}^2$ per-frame deceleration shockwave).

### E. Trajectory Deviation
$$\theta_t = \left(\operatorname{atan2}(\Delta y, \Delta x)\cdot \frac{180}{\pi} + 360^\circ\right) \bmod 360^\circ$$
$$\Delta \theta_t = \min\Big(|\theta_{\text{obs}, t} - \theta_{\text{exp}, t}|,\; 360^\circ - |\theta_{\text{obs}, t} - \theta_{\text{exp}, t}|\Big)$$
$$\mathbf{e}_p = \left\|\mathbf{p}_{\text{obs}, t} - (\mathbf{p}_{t-1} + \mathbf{v}_{t-1}\Delta t)\right\|_2$$
- **Collision Indicator Role:** Side-impact collisions, swerving maneuvers, and post-impact vehicle spins produce sudden angular deflections $\Delta \theta_t > 45^\circ$ (or $> 75^\circ$ for single-vehicle loss-of-control spins) combined with spatial overlap or high speed prior to impact.
- **Worked Example:**
  - A vehicle traveling eastbound has expected heading $\theta_{\text{exp}} = 0^\circ$ (or $180^\circ$ westbound) and deflects upon side impact to $\theta_{\text{obs}} = 52^\circ$:
  - $\Delta \theta = \min(|52^\circ - 0^\circ|,\; 360^\circ - 52^\circ) = \mathbf{52^\circ} > 45^\circ$, triggering `score_angle` $= \min(100, \frac{52}{100}\times 100) = 52.0$.

### F. Temporal Validation Window
$$T_v = \frac{N - 1}{FPS}$$
- **Variables:**
  - $N$: Consecutive anomaly frames required to confirm an accident (`MIN_TEMPORAL_CONFIRM_FRAMES = 3` in `config.py`).
  - $T_v$: Time span from the first anomaly frame ($k=1$) to confirmation ($k=N$).
- **How It Reduces False Positives:** Single-frame YOLO bounding-box jitter, transient occlusion, or momentary perspective overlap between passing vehicles lasts 1–2 frames and fails to sustain $N \ge 3$ consecutive anomaly frames. Consequently, single-frame spikes are held at `SUSPECTED_ACCIDENT` (or decay back to `NORMAL_TRAFFIC`) without creating confirmed accident alerts.
- **Measured Calculation (`sample_accident` at $24\text{ FPS}$, $N=3$):**
  - Frame 34 (`SUSPECTED_ACCIDENT`, `consec = 1`) $\rightarrow$ Frame 35 (`SUSPECTED_ACCIDENT`, `consec = 2`) $\rightarrow$ Frame 36 (`CONFIRMED_ACCIDENT`, `consec = 3`).
  - $T_v = \frac{3 - 1}{24} = \frac{2}{24} = 0.0833\text{ s} = \mathbf{83.3\text{ ms}}$ (matching observed timestamp delta $1.46\text{ s} - 1.38\text{ s} = 0.08\text{ s}$).
  - At live CPU throughput ($FPS = 27.6$): $T_v = \frac{3 - 1}{27.6} = 0.0725\text{ s} = \mathbf{72.5\text{ ms}}$.

### G. Total Accident Detection Latency
$$T_{\text{total}} = T_{\text{inference}} + T_{\text{validation}} + T_{\text{communication}}$$
*(More completely: $T_{\text{total}} = T_{\text{capture}} + T_{\text{inference}} + T_{\text{tracking + physics}} + T_{\text{validation}} + T_{\text{communication}}$.)*
- **Worked Calculation Using Measured CPU Latency (`640 px`):**
  - $T_{\text{inference}} = 36.3\text{ ms}$ (measured mean `yolov8n.pt` @ `640 px`)
  - $T_{\text{validation}} = \frac{3-1}{27.6} \times 1000 = 72.5\text{ ms}$
  - $T_{\text{communication}}$ (local JSON/MJPEG/disk snapshot write, nominal estimate): $12.0\text{ ms}$
  - $T_{\text{total}} = 36.3 + 72.5 + 12.0 = \mathbf{120.8\text{ ms}}$ ($\approx 0.121\text{ s}$ from impact onset frame to confirmed alert).

### H. Detection Accuracy, Precision, Recall & F1-Score
$$Accuracy = \frac{TP + TN}{TP + TN + FP + FN} \times 100$$
$$Precision = \frac{TP}{TP + FP} \times 100, \qquad Recall = \frac{TP}{TP + FN} \times 100, \qquad F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}$$
- **Illustrative Worked Example (Hypothetical 60-clip Benchmark; NOT a measured multi-dataset claim):**
  - Suppose an evaluation suite contains 60 video clips with $TP = 18,\; TN = 40,\; FP = 1,\; FN = 1$:
  - $Accuracy = \frac{18 + 40}{18 + 40 + 1 + 1} \times 100 = \frac{58}{60}\times 100 = \mathbf{96.67\%}$
  - $Precision = \frac{18}{18 + 1}\times 100 = \mathbf{94.74\%}$
  - $Recall = \frac{18}{18 + 1}\times 100 = \mathbf{94.74\%}$
  - $F1 = 2 \times \frac{94.74 \times 94.74}{94.74 + 94.74} = \mathbf{94.74\%}$.

### I. False Positive Rate (FPR)
$$FPR = \frac{FP}{FP + TN} \times 100$$
- **Evaluating False Alarms in Ordinary Traffic:** Record continuous normal-flow traffic clips (parallel lane cruising, red-light queuing, pedestrian crossings, motorcycle riders overlapping their bikes, shadows/rain). Any confirmed alert on a collision-free segment counts as $FP$, while collision-free segments with zero confirmed alerts count as $TN$.
- **Measured Observation on Sample Normal Flow:** On `normal_traffic.mp4` (120 frames), AURA-VISION logged `0` false alerts (`max_risk = 0.0%`, $120/120$ frames `NORMAL_TRAFFIC`). Note: A single synthetic sample clip is insufficient for statistical FPR claims; Section 3 defines the full multi-clip evaluation protocol.
- **Illustrative Example (with $FP = 1, TN = 40$):** $FPR = \frac{1}{1 + 40} \times 100 = \mathbf{2.44\%}$.

---

## 3. Experimental Evaluation Framework

To publish rigorous results in an IEEE/journal paper or complete patent specification, execute the following 8-part test protocol on held-out real-world CCTV datasets (e.g., **CADP**, **DAD**, **DADA-2000**, **DoTA**, plus local Indian traffic footage):

| # | Evaluation Metric | Protocol & Ground-Truth Definition |
|---|---|---|
| 1 | **Average FPS** | Measure end-to-end loop rate (`capture + resize + YOLOv8n + ByteTrack + AccidentDetector + annotate`) over $\ge 1{,}000$ continuous frames at `640`, `480`, and `384` px. |
| 2 | **Accident Detection Latency** | Annotate ground-truth impact onset frame $f_{\text{impact}}$ manually; compute $(f_{\text{confirmed}} - f_{\text{impact}})/FPS + T_{\text{inference}} + T_{\text{comm}}$ (also known as Time-to-Accident / Mean Time-to-Detection). |
| 3 | **Vehicle Detection Accuracy** | Evaluate per-class **mAP@0.50** and **mAP@0.50:0.95** on `car`, `motorcycle`, `bus`, `truck`, `bicycle`, `person` (plus custom `scooter` and `auto_rickshaw` test splits). |
| 4 | **False-Positive Rate (FPR)** | Run $\ge 100$ collision-free clips covering dense traffic queues, parallel lane merges, occlusions, and two-wheeler riders; compute $FPR = FP / (FP + TN) \times 100$ and false alarms per hour. |
| 5 | **Missed Accident Rate (FNR)** | Run $\ge 100$ crash clips (rear-end, T-bone, head-on, pedestrian-vehicle, single-vehicle spin/wall crash); compute $FNR = FN / (FN + TP) \times 100$. |
| 6 | **Tracking Consistency** | Measure **MOTA**, **IDF1**, and **ID Switches (IDSW)** on multi-vehicle occlusion sequences using ByteTrack vs. IoU fallback. |
| 7 | **Lighting & Weather Robustness** | Stratify Precision/Recall/FPR across **Daylight**, **Dusk/Glare**, **Nighttime (headlight bloom)**, and **Rain/Fog** subsets. |
| 8 | **Hardware Scaling Matrix** | Profile latency, FPS, CPU %, RAM MB, and GPU VRAM MB across **CPU-only** (Intel Core i7 HX), **Laptop GPU** (RTX 4050 6 GB FP16), and **Edge Device** (e.g., NVIDIA Jetson Orin Nano). |

### Measured Baseline Results Already Observed in This Session (CPU Fallback: `torch 2.13.0+cpu`, `Ultralytics 8.4.129`)
- **Model Scaling (`test_pipeline.py`, `accident_scenario.mp4`, 15 frames):**
  - `yolov8n.pt` @ `640 px`: `36.3 ms` mean latency (`27.6 FPS`, `24` detections)
  - `yolov8n.pt` @ `480 px`: `25.0 ms` mean latency (`40.0 FPS`, `30` detections)
  - `yolov8n.pt` @ `384 px`: `21.1 ms` mean latency (`47.4 FPS`, `38` detections)
  - `yolo26n.pt` @ `640 px`: `37.0 ms` mean latency (`27.1 FPS`, `4` detections)
- **Full-Video Pipeline Behaviour (`sample_data/demo_telemetry.json`, 24 FPS video):**
  - `normal_traffic.mp4` (120 frames): `27.75 ms` mean inference, `max_risk = 0.0%`, `0` incidents.
  - `accident_scenario.mp4` (130 frames): `29.09 ms` mean inference, `SUSPECTED_ACCIDENT` at Frame 34 (`82%`), `CONFIRMED_ACCIDENT` at Frame 36 (`85%`, `consec = 3`), `1` logged incident.

---

## 4. Indian Patentability Assessment (Patents Act, 1970 & CRI Guidelines 2025)

### 4.1 Statutory Criteria & Section 3(k) Analysis
Under the **Indian Patents Act, 1970**:
1. **Novelty — Section 2(1)(j):** The claimed technical features as a whole must not be anticipated by any single prior-art document published anywhere in the world before the filing date.
2. **Inventive Step — Section 2(1)(ja):** Must involve a technical advance over existing knowledge or economic significance (or both) that is non-obvious to a person skilled in the art.
3. **Industrial Applicability — Section 2(1)(ac):** Readily satisfied by traffic surveillance, smart-city ITS, highway monitoring, and emergency dispatch systems.
4. **Section 3(k) & Revised CRI Guidelines (2025):** Section 3(k) excludes *"a mathematical or business method or a computer programme per se or algorithms."* Under CGPDTM's **Revised CRI Guidelines (2025)** and judicial precedent (*Ferid Allani v. Union of India*, *Microsoft Technology Licensing*), an AI/computer-vision invention is **not barred** by Section 3(k) if it demonstrates a **further technical effect** solving a concrete technical problem (e.g., reducing false hardware/network emergency dispatches, preserving GPU VRAM / real-time frame-rate guarantees on resource-constrained surveillance hardware, or generating physically coupled control/dispatch triggers).
5. **Sufficiency of Disclosure (2025 CRI Guidelines):** Simply stating "an AI model detects an accident" is insufficient; the specification must disclose concrete architecture, thresholds, state transitions, and hardware interaction.

### 4.2 Prior-Art Comparison Table

| Prior Art Reference | Core Approach | Strengths | Limitations Compared to AURA-VISION |
|---|---|---|---|
| **US20130204515A1** (*Traffic accident detection device and method*) | Monitors observation area, tracks position/speed, checks sudden acceleration/deceleration & proximity | Establishes foundational kinematic sudden-deceleration detection | Lacks lightweight deep-learning multi-class road-user classification, rider-vehicle co-detection filtering, and 4-tier temporal escalation |
| **US7348895B2** (*Advanced automobile accident detection & reporting*) | Automated traffic video buffer & event trigger recording | Early video-event buffering & reporting pipeline | Relies on older sensor/video triggers without multi-object ByteTrack kinematic fusion |
| **CN118658297A** (*Intelligent traffic accident recognition device and method*) | Visual recognition applied to real-time traffic accident identification | Targets real-time visual recognition efficiency | Does not teach AURA-VISION's specific spatial-kinematic gating and 4-tier temporal persistence state machine |
| **MDPI (Nov 2026)** (*Sudden Vehicle Stops in Surveillance Videos*) | YOLOv3 + ByteTrack scoring pre-stop speed & deceleration | Effective false-positive filtering on sudden stops | Focused on sudden-stop scoring rather than AURA-VISION's 4-factor fusion (IoU + decel + angular deflection + stoppage) with rider/parallel-queue rejection |
| **Trajectory & Influence Maps (2023)** | Object detection + trajectory tracking + CNN spatiotemporal influence maps | Captures spatiotemporal interaction patterns | Higher compute footprint (CNN influence maps) compared to lightweight heuristic kinematic evaluation on edge hardware |
| **PLOS ONE (Oct 2026)** (*Adaptive YOLO + DeepSORT + IoT*) | Adaptive YOLOv9 + DeepSORT with spatio-temporal attention | End-to-end IoT emergency signaling | Heavy model + DeepSORT Re-ID overhead vs. YOLOv8n + ByteTrack + VRAM-aware CPU fallback |

### 4.3 Honest Patentability Critique & How to Make AURA-VISION Defensible
- **What is NOT patentable on its own:** Merely combining pretrained **YOLOv8n** + **ByteTrack** + computing $\Delta v/\Delta t$ or bounding-box overlap is **not** patentable—it would face immediate Section 2(1)(ja) (obviousness) and Section 3(k) (algorithm *per se*) objections.
- **Genuinely Differentiating Technical Contributions in Current Code + Recommended Enhancements:**
  1. **Kinematic-Spatial Decoupling Gate (`accident_detector.py`):** Explicitly blocks high bounding-box IoU overlaps from triggering alerts unless accompanied by independent kinematic shockwave evidence (`score_decel > 20` OR `score_stop > 50` OR `score_angle > 30`), preventing perspective pass-by false alarms.
  2. **Semantic Rider/Occupant & Parallel-Queue Rejection Filters:** Uses spatial containment + circular heading-difference bounds (`h_dist < 60 deg` and speed delta `< 3.5 px/f`) to suppress false vehicle-pedestrian collision alerts for motorcycle/bicycle riders and crawling traffic queues.
  3. **4-Tier Temporal Escalation State Machine (`NORMAL_TRAFFIC` $\rightarrow$ `COLLISION_RISK` $\rightarrow$ `SUSPECTED_ACCIDENT` $\rightarrow$ `CONFIRMED_ACCIDENT`):** Consolidates ongoing incidents with peak-risk snapshot updating (`_update_accident_event`) and temporal frame persistence ($N \ge 3$) before triggering dispatch/storage I/O.
  4. **Hardware-Adaptive Inference Controller (`detector.py`, `app.py`):** Single-pipeline producer-consumer MJPEG architecture with runtime resolution switching (`640`/`480`/`384`), FP16 CUDA-to-CPU OOM recovery, and client-side browser fallback.
  5. **Recommended Additions Before Complete Filing (to further strengthen Inventive Step):**
     - **Perspective Homography / Pixel-to-World Self-Calibration** (eliminating camera-angle scale bias in deceleration thresholds).
     - **Dynamic Resolution Scaling** (automatically dropping $640 \rightarrow 480 \rightarrow 384$ when queue latency exceeds $T_f$ budget, creating a clear *computer-hardware technical effect* under CRI Guidelines 2025).

### 4.4 Provisional vs. Complete Specification & IP India Filing Roadmap
- **Recommendation:** File a **Provisional Specification (Form 2 + Form 1)** first if you want to lock your priority date immediately before publishing an IEEE/journal paper or demoing publicly (remember: public disclosure before filing destroys novelty in India unless covered by narrow grace exceptions!). Then complete the 8-part real-world dataset experiments (Section 3) and add dynamic resolution/homography calibration within **12 months** when filing the **Complete Specification**.
- **Official IP India E-Filing Fee Tier (Natural Person / Student / Educational Institution / DPIIT Startup):**
  - Filing Form 1 + Provisional (or direct Complete) Specification ($\le 30$ pages, $\le 10$ claims): **₹1,600**
  - Complete Specification filed within 12 months after Provisional ($\le 30$ pages, $\le 10$ claims): **₹0**
  - Early Publication (Form 9, optional): **₹2,500** (automatic publication at 18 months is ₹0)
  - Request for Examination (Form 18, mandatory within 31 months): **₹4,000** (or Form 18A Expedited Examination: **₹8,000** for eligible applicants).

---

## 5. Structured Indian Patent Specification Draft (13 Sections)

### 1. Title of Invention
**SYSTEM AND METHOD FOR REAL-TIME ROAD ACCIDENT DETECTION USING KINEMATIC-SPATIAL DECOUPLING AND MULTI-FRAME TEMPORAL VALIDATION**

### 2. Abstract
A real-time road-user monitoring and vehicle accident detection system and method are disclosed. Video frames from a traffic camera are processed by a lightweight neural object detector (YOLOv8n) with duplicate-class suppression and tracked across consecutive frames via ByteTrack to construct per-object kinematic state vectors comprising displacement, smoothed speed, deceleration shockwave, circular heading angle, and post-impact stoppage. Pairwise and single-vehicle interactions are evaluated by a kinematic-spatial decoupling gate that prevents bounding-box overlap alone from raising false collision alerts, alongside semantic rider-occupant and parallel-traffic queue filters. A composite four-factor risk score drives a multi-frame temporal state machine that escalates traffic state across four tiers—Normal Traffic, Collision Risk, Suspected Accident, and Confirmed Accident—requiring sustained anomaly persistence over $N$ consecutive frames before capturing forensic snapshot evidence and dispatching structured incident alerts.

### 3. Technical Field
The present invention relates generally to Intelligent Transportation Systems (ITS) and computer vision surveillance, and more particularly to an edge-capable, multi-frame kinematic validation system and method for distinguishing genuine vehicular collisions from benign visual overlaps and normal traffic congestion in real time.

### 4. Background of Invention
Traffic surveillance cameras are widely deployed along urban intersections and highways, yet manual monitoring of continuous video feeds suffers from operator fatigue and delayed emergency response. Existing automated video-based accident detectors commonly suffer from two opposing technical drawbacks: (a) heavy deep neural architectures require high-memory datacenter GPUs, causing frame drops on edge/laptop hardware, and (b) naive bounding-box overlap or single-frame threshold detectors generate excessive false alarms during perspective vehicle pass-bys, stop-and-go traffic queues, and motorcycle rider co-detections.

### 5. Problem Statement
There is a technical need for a resource-efficient, real-time traffic monitoring architecture that executes reliably on constrained GPU/CPU hardware while eliminating false-positive collision alerts caused by non-impact visual overlaps, normal braking queues, and transient single-frame detection jitter.

### 6. Objectives
1. To perform real-time road-user detection and persistent ID tracking on consumer GPU or CPU hardware using a lightweight neural backbone and resolution-configurable pipeline.
2. To decouple object detection from collision classification by requiring physical kinematic impact signatures alongside spatial proximity or overlap.
3. To suppress false positives arising from two-wheeler riders, parallel crawling queues, and single-frame bounding-box jitter via semantic filtering and $N$-frame temporal persistence.
4. To classify traffic into four actionable severity tiers and consolidate multi-frame incident snapshots into structured JSON/CSV forensic records.

### 7. Summary of Invention
According to one aspect, the system comprises: (i) a hardware-adaptive video ingestion and single-pipeline inference engine; (ii) a lightweight object detector with same-class duplicate suppression and dynamic class-alias mapping; (iii) a ByteTrack multi-object kinematic tracker maintaining speed, deceleration, heading delta, and stoppage histories per track ID; (iv) a collision physics analyzer incorporating rider-occupant and parallel-queue rejection filters and a kinematic-spatial decoupling gate; and (v) a four-tier temporal validator that confirms accidents only after $N$ consecutive anomaly frames and updates peak-risk incident snapshots during an active cooldown window.

### 8. Detailed Description of Embodiments
- **Hardware & Streaming Engine:** A producer thread captures frames from a camera or video file, downscales frames exceeding $960 \times 540$ while preserving aspect ratio, and shares a single JPEG-encoded frame buffer across HTTP clients via a condition variable, preventing redundant neural inference per viewer. On CUDA GPUs, FP16 inference is utilized with automatic Out-of-Memory catch-and-fallback to CPU execution.
- **Detection & Class Mapping:** At load time, `model.names` is inspected against canonical road-user aliases (`person`, `bicycle`, `car`, `motorcycle`, `scooter`, `bus`, `truck`, `auto_rickshaw`, `three_wheeler`), preventing custom three-wheeler/scooter classes from being mislabeled as `car`. Same-class detections exceeding IoU $0.72$ are suppressed post-NMS.
- **Kinematics & Filtering:** For each confirmed track (`hits >= 2`), velocity $(v_x, v_y)$, EMA smoothed speed, deceleration shockwave, heading angle, and stoppage flags are updated. Pairwise evaluation skips pedestrian-pedestrian pairs, rider-motorcycle/bicycle co-detections, vehicle-occupant overlaps with aligned headings ($\Delta\theta < 60^\circ$ or speed delta $< 3.5\text{ px/f}$), and parallel traffic queues ($\Delta\theta < 25^\circ$, speed delta $< 2.0\text{ px/f}$, decel $< 3.0\text{ px/f}$).
- **Four-Factor Risk & Temporal State Machine:** Evaluates $S_{\text{IoU}}$, $S_{\text{decel}}$, $S_{\text{angle}}$, and $S_{\text{stop}}$. Spatial contact alone without kinematic impact cannot trigger high-tier collision scoring. An exponentially smoothed risk score drives the 4-tier state machine requiring `consecutive_anomaly_frames >= 3` (`MIN_TEMPORAL_CONFIRM_FRAMES`) to emit `CONFIRMED_ACCIDENT`.

### 9. Mathematical Methodology
*(Incorporates Equations A–I and the 4-factor weighted fusion $R = \min(100, \max(0, 0.30 S_{\text{IoU}} + 0.30 S_{\text{decel}} + 0.25 S_{\text{angle}} + 0.15 S_{\text{stop}}))$ with the kinematic-impact gate detailed in Section 2 above.)*

### 10. System Architecture
*(Refer to the System Architecture Flowchart in Section 1.2 above.)*

### 11. Process Flowchart & Algorithm Pseudocode

```mermaid
flowchart TD
    S(["Start Frame t"]) --> CAP["Acquire & Resize Frame (<= 960x540)"]
    CAP --> DET["YOLOv8n + ByteTrack -> Detections & Track IDs"]
    DET --> KIN["Update VehicleState (v, decel, heading, is_stopped)"]
    KIN --> PAIR["Pairwise & Single-Vehicle Analysis"]
    PAIR --> FILT{"Rider / Queue / Non-Impact Overlap?"}
    FILT -->|"Yes"| ZERO["Pair Risk = 0"]
    FILT -->|"No"| FUSE["Compute Composite Risk R_t"]
    ZERO --> AGG["rawMax = max(R_t)"]
    FUSE --> AGG
    AGG --> TEMP{"rawMax >= 35%?"}
    TEMP -->|"Yes"| INC["consecFrames += 1"]
    TEMP -->|"No"| DEC["consecFrames = max(0, consecFrames - 1)"]
    INC --> TIER["Classify Tier (4-Tier State Machine)"]
    DEC --> TIER
    TIER --> CONF{"R >= 80% AND consecFrames >= 3?"}
    CONF -->|"Yes"| LOG["CONFIRMED_ACCIDENT -> Save/Update Snapshot & Log"]
    CONF -->|"No"| OUT["Emit Telemetry & Annotated Frame"]
    LOG --> OUT
```

**Algorithm 1: Multi-Frame Kinematic Accident Validation**
```text
INPUT:  Video frame F_t, frame index t, active tracker state T, risk threshold tau
OUTPUT: Tier label L_t, smoothed risk score R_t, alert flag A_t

1.  D_t <- YOLOv8n_Track(F_t, tracker=ByteTrack, conf=0.25, iou=0.45)
2.  D_t <- DeduplicateSameClass(D_t, iou_thresh=0.72)
3.  T   <- UpdateKinematics(T, D_t)        // v, smoothed_speed, decel, heading_delta, is_stopped
4.  raw_max <- 0, hazard_ids <- []
5.  FOR each pair (u, v) of confirmed tracks in T:
6.      IF (u.class == person AND v.class == person) CONTINUE
7.      IF IsRiderOrOccupant(u, v) OR IsParallelQueue(u, v) CONTINUE
8.      Compute IoU, closing_speed, S_iou, S_decel, S_angle, S_stop
9.      IF (S_iou == 0 AND S_decel == 0) CONTINUE
10.     has_impact <- (S_decel > 20 OR S_stop > 50 OR S_angle > 30)
11.     IF ((S_iou >= 80 OR IoU >= 0.12) AND has_impact):
12.         r_uv <- max(82, 0.35*S_iou + 0.35*S_decel + 0.15*S_angle + 0.15*S_stop)
13.     ELSE:
14.         r_uv <- 0.30*S_iou + 0.30*S_decel + 0.25*S_angle + 0.15*S_stop
15.     IF r_uv > raw_max: raw_max <- r_uv; hazard_ids <- [u.id, v.id]
16. FOR each single vehicle v in T (hits >= 4):
17.     Evaluate barrier crash or violent spin (> 75 deg) -> update raw_max
18. IF raw_max >= 35: consec <- consec + 1 ELSE consec <- max(0, consec - 1)
19. Update EMA smoothed R_t from raw_max
20. IF (R_t >= 80 AND consec >= 3): L_t <- CONFIRMED_ACCIDENT; A_t <- True
21. ELSE IF (R_t >= 60):            L_t <- SUSPECTED_ACCIDENT; A_t <- True
22. ELSE IF (R_t >= 35):            L_t <- COLLISION_RISK;     A_t <- (R_t >= tau)
23. ELSE:                           L_t <- NORMAL_TRAFFIC;     A_t <- False
24. IF A_t AND R_t >= tau: RecordOrUpdateIncidentSnapshot(F_t, L_t, R_t, hazard_ids)
25. RETURN (L_t, R_t, A_t)
```

### 12. Experimental Validation
- **Verified Local Implementation Tests:** Automated pipeline verification (`test_pipeline.py`) confirmed YOLOv8n loading/fallback, ByteTrack ID persistence, overlap-without-impact rejection (`NORMAL_TRAFFIC` at `30.0%`), 3-frame confirmation (`SUSPECTED_ACCIDENT` $\rightarrow$ `CONFIRMED_ACCIDENT`), zero false alarms across 120 frames of `normal_traffic.mp4`, and confirmed detection on `accident_scenario.mp4` (`85.0%` peak risk) at `27.6–47.4 FPS` on CPU (`640–384 px`).
- **Pending Full-Dataset Validation (for Complete Specification):** Execute Section 3 across annotated external CCTV crash datasets (CADP/DADA/DoTA) and RTX 4050 CUDA hardware to establish statistically significant $Precision$, $Recall$, $F1$, and $FPR$ metrics.

### 13. Draft Patent Claims (Structured for Indian Patent Office Section 3(k) Compliance)

> [!NOTE]
> The claims below emphasize **hardware resource control, real-time physical-event state transitions, and measurable false-dispatch reduction** rather than abstract mathematical formulas *per se*. Have a registered Indian Patent Agent review and refine claims prior to filing.

1. **Claim 1 (Independent System Claim):** A real-time road-incident detection and surveillance hardware-software system comprising:
   - a video capture interface configured to receive sequential traffic video frames from an optical camera source and normalize frame dimensions within a shared memory buffer;
   - a processor coupled to a memory storing instructions executed by a single-pipeline background worker thread, the processor configured to:
     - execute a lightweight neural object detector on each frame to output bounding boxes, class labels, and confidence scores, with runtime switching between CUDA half-precision execution and CPU fallback upon memory-exhaustion detection;
     - suppress duplicate same-class bounding boxes exceeding a spatial overlap threshold and assign persistent tracking identifiers across consecutive frames;
     - compute per-track kinematic vectors comprising smoothed pixel velocity, deceleration shockwave, circular heading deflection, and post-impact stoppage;
     - apply a kinematic-spatial decoupling gate that prevents bounding-box overlap between two tracked objects from elevating an accident tier unless accompanied by an independent kinematic impact condition exceeding a deceleration, stoppage, or deflection threshold; and
     - operate a four-tier temporal state machine requiring sustained anomaly persistence over at least $N$ consecutive processed frames before transitioning from a suspected state to a confirmed accident state and writing a consolidated incident snapshot to non-volatile storage.
2. **Claim 2 (Dependent — Rider & Queue Suppression):** The system of claim 1, wherein the processor further suppresses false collision alerts by rejecting object pairs comprising a pedestrian and a two-wheeled vehicle within a spatial proximity envelope, and rejecting parallel vehicle pairs exhibiting aligned heading angles and speed differentials below a crawling-queue threshold without deceleration shockwaves.
3. **Claim 3 (Dependent — Producer-Consumer Streaming):** The system of claim 1, wherein the single-pipeline background worker encodes each annotated frame once into a shared byte buffer synchronized via a thread condition variable, enabling concurrent client monitoring streams without duplicating neural network inference calls.
4. **Claim 4 (Dependent — Custom Road-User Class Mapping):** The system of claim 1, wherein the neural detector dynamically inspects model class metadata at load time against a canonical road-user alias map to distinguish three-wheelers and scooters from passenger cars without modifying downstream kinematic evaluation logic.
5. **Claim 5 (Independent Method Claim):** A computer-implemented method for real-time vehicle accident validation executed on a surveillance computing device, comprising steps corresponding to the detection, duplicate suppression, kinematic state estimation, rider/queue filtering, kinematic-spatial decoupling, and $N$-frame temporal confirmation state transitions of claims 1–4.
