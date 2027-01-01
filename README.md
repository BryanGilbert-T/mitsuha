# Mitsuha — Counterfactual Multi-Agent RL Defense vs. the 73–9 Warriors

**Mitsuha** trains a 5-agent **Permutation-Equivariant Entity-Attention CTDE MAPPO** defense to guard **real 25-FPS SportVU optical tracking possessions** of the historic **2015–16 (73–9) Golden State Warriors** (Steph Curry, Klay Thompson, Draymond Green, Harrison Barnes, Andre Iguodala, Andrew Bogut).

Instead of synthetic AI-vs-AI or naive frozen replays, Mitsuha evaluates defenses using a **calibrated Court-Wide Expected Possession Value (EPV)** model grounded in real NBA closest-defender-distance shooting stats (`nba_api`) + a **Reactive Warriors Offense Brain** (drive-lane steering & 0.6s open-shooter pass-and-shoot punish) so blown rotations are immediately punished by wide-open 3s and layups.

---

## Locked Unseen Test Results (297 Real Possessions: `CHI @ GSW`, `GSW @ IND`, `GSW @ DAL`)

Trained strictly on 10 separate games (**1,039 plays**) and validated on 2 separate games (**240 plays**) with zero game leakage. All counterfactual policies obey identical 5 Hz NBA kinematics (`v_max = 22.0 ft/s`, `a_max = 18.0 ft/s²`, screen collision resolution, `0` out-of-bounds frames).

| Policy | Mean EPV | Terminal EPV | Reward | Punish % | Curry Dist | Big Sag | Grav Sep | Rim Prot % | Drive EPV | Physics OK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Mitsuha-MAPPO v2 (No-Gravity)** | **1.005** | **1.042** | **1.485** | **19.9%** | 4.50 ft | 5.35 ft | +0.68 ft | 71.1% | 0.186 | True |
| **Mitsuha-MAPPO v2 (Gravity-Aware)** | **1.008** | 1.060 | 1.442 | 24.2% | **4.39 ft** | **7.72 ft** | **+3.15 ft** | **78.2%** | **0.151** | True |
| Man-to-Man (Gravity-Aware) | 1.014 | 1.052 | 1.477 | 20.9% | 4.40 ft | 7.47 ft | +2.92 ft | 78.0% | 0.150 | True |
| Switch-All (Gravity-Aware) | 1.015 | 1.058 | 1.461 | 21.5% | 4.41 ft | 7.47 ft | +2.93 ft | 77.7% | 0.151 | True |
| Real NBA (SportVU) | 1.065 | 1.289 | 0.879 | 63.6% | 5.96 ft | 7.62 ft | +1.07 ft | 67.9% | 0.191 | — |
| Naive Paint-Collapse (Sanity) | 1.082 | 1.303 | 0.583 | 72.7% | 9.82 ft | 10.24 ft | -0.59 ft | 89.0% | 0.188 | True |

---

## Project Architecture

```text
mitsuha/
├── app.py                              # Interactive Gradio / Hugging Face Space app (3 tabs)
├── demo_assets/                        # Compact trained checkpoints, gravity table & 30 unseen plays
├── configs/
│   └── data.yaml                       # 2015-16 Warriors constants, court bounds, splits
├── src/
│   ├── fetch_nba_stats.py              # Pulls & caches 2015-16 Warriors defender-distance gravity
│   ├── parse_sportvu.py                # Downloads & parses real 2015-16 Warriors SportVU plays (5 Hz)
│   ├── build_dataset.py                # Game-level 70/15/15 train/val/test split builder (zero leakage)
│   ├── epv_model.py                    # Calibrated Court-Wide EPV model (shot + pass-lane + rim-drive)
│   ├── env_basketball.py               # 5-Defender NBA Physics Env + Reactive Warriors Offense Brain
│   ├── baselines.py                    # Real NBA / Man-to-Man / Switch-All / Naive Collapse evaluator
│   ├── mappo.py                        # Permutation-Equivariant Entity-Attention CTDE MAPPO v2
│   ├── analytics.py                    # Emergent NBA tactics, gravity separation & physics sanity suite
│   ├── interactive_court.py            # Interactive Plotly half-court Ghost Replay & gravity heatmaps
│   └── visualize.py                    # Regulation NBA half-court & fixed-canvas animated GIF renderer
├── notebooks/
│   ├── 01_day1_quickstart.ipynb        # Week 1 data & animation quickstart
│   ├── 02_week2_epv_and_env.ipynb      # Week 2 dataset scale-up, EPV heatmaps & baseline benchmarks
│   ├── 03_week3_mappo_training.ipynb   # Week 3 GPU Entity-Attention CTDE MAPPO & gravity ablation
│   └── 04_week4_launch_demo.ipynb      # Week 4 live Gradio demo & 1-click Hugging Face Space deploy
├── tests/
│   ├── test_week1.py                   # Week 1 data & parser tests
│   ├── test_week2.py                   # Week 2 EPV, NBA physics, Reactive Brain & baseline tests
│   ├── test_week3.py                   # Week 3 ablation, tactics & Entity-Attention invariance tests
│   └── test_week4.py                   # Week 4 demo bundle, Plotly, Gradio & GIF verification tests
└── requirements.txt
```

---

## Launch the Interactive Demo

- **Colab Pro / 1-Click Hugging Face Space Deploy:** Open `notebooks/04_week4_launch_demo.ipynb` from GitHub (`BryanGilbert-T/mitsuha`) on a CPU runtime and run all cells to launch a live public Gradio link—or set `HF_USERNAME` + `HF_TOKEN` in Step 2 to publish permanently to `huggingface.co/spaces/<HF_USERNAME>/mitsuha`.
- **Local:**
  ```bash
  pip install -r requirements.txt
  python app.py
  ```

---

## 4-Week Roadmap (Complete!)

- **Week 1 (Complete):** Real 2015–16 SportVU `.7z` Warriors ingestion (all 42 archived games), `nba_api` shooter gravity, game-level train/val/test splitter, and animated half-court replay viewer.
- **Week 2 (Complete):** Decomposed Court-Wide EPV model, 5-defender NBA physics environment, Reactive Pass/Shot Brain + drive-lane steering, and Real NBA / Man-to-Man / Switch-All / Naive baselines.
- **Week 3 (Complete):** Permutation-Equivariant Entity-Attention CTDE MAPPO v2 trained on Colab Pro L4, Gravity vs. No-Gravity ablation, strict physics sanity verification, and emergent tactics analytics.
- **Week 4 (Complete):** Interactive Gradio / Hugging Face Space (`app.py`) with live Plotly Ghost Replay, real-time EPV curves & threat rings, Shooting Gravity Explorer, fixed-canvas GIF export, and 1-click HF Space deployer.
