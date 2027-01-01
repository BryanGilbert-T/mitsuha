# Mitsuha — Counterfactual Multi-Agent RL Defense vs. the 73–9 Warriors

**Mitsuha** trains a 5-agent cooperative Multi-Agent RL (**MAPPO**) defense to guard **real 25-FPS SportVU tracking possessions** of the historic **2015–16 (73–9) Golden State Warriors** (Steph Curry, Klay Thompson, Draymond Green, Harrison Barnes, Andre Iguodala).

Instead of synthetic AI-vs-AI or naive frozen replays, Mitsuha evaluates defenses using a **calibrated Court-Wide Expected Possession Value (EPV)** model grounded in real NBA defender-distance shooting stats (`nba_api`) + a **Reactive Warriors Brain** (pass/shoot & drive-lane steering) so bad rotations immediately get punished by open shooters.

---

## Project Architecture

```text
mitsuha/
├── configs/
│   └── data.yaml                    # 2015-16 Warriors constants, court bounds, splits
├── src/
│   ├── fetch_nba_stats.py           # Pulls & caches 2015-16 Warriors defender-distance gravity
│   ├── parse_sportvu.py             # Downloads & parses real 2015-16 Warriors SportVU plays (5 Hz)
│   ├── build_dataset.py             # Game-level 70/15/15 train/val/test split builder (zero leakage)
│   ├── epv_model.py                 # Calibrated Court-Wide EPV model (shot + pass-lane + rim-drive)
│   ├── env_basketball.py            # 5-Defender NBA Physics Env + Reactive Warriors Offense Brain
│   ├── baselines.py                 # Real NBA / Man-to-Man / Switch-All / Naive Collapse evaluator
│   ├── mappo.py                     # 5-Agent CTDE MAPPO trainer, BC warm-start & checkpoint wrapper
│   ├── analytics.py                 # Emergent NBA tactics, gravity separation & physics sanity suite
│   └── visualize.py                 # Regulation NBA half-court & animated Ghost Replay renderer
├── notebooks/
│   ├── 01_day1_quickstart.ipynb     # Google Colab Pro Day 1 data & animation quickstart
│   ├── 02_week2_epv_and_env.ipynb   # Week 2 dataset scale-up, EPV heatmaps & baseline benchmarks
│   └── 03_week3_mappo_training.ipynb # Week 3 GPU CTDE MAPPO training, gravity ablation & highlights
├── tests/
│   ├── test_week1.py                # Week 1 data & parser tests
│   ├── test_week2.py                # Week 2 EPV, NBA physics, Reactive Brain & baseline tests
│   └── test_week3.py                # Week 3 ablation, tactics analytics & CTDE MAPPO tests
└── requirements.txt
```

---

## Day 1 Quickstart (Google Colab Pro)

1. Push this repository to GitHub (or upload `notebooks/01_day1_quickstart.ipynb` directly to Google Colab Pro).
2. Create a folder `mitsuha/` in your Google Drive (`MyDrive/mitsuha/`).
3. Open `notebooks/01_day1_quickstart.ipynb` in Colab Pro (**CPU** or **L4** runtime is plenty for Week 1) and run all cells to:
   - Fetch and cache 2015–16 Warriors shooter gravity tables (`warriors_gravity.parquet`).
   - Download and parse real 2015–16 Warriors SportVU `.7z` game logs directly from the public mirrors (`sealneaward/nba-movement-data` / `linouk23/NBA-Player-Movements` — all 42 archived 73–9 season games, ~6 MB each).
   - Render your first animated 73–9 Golden State Warriors half-court play!

---

## 4-Week Roadmap

- **Week 1 (Complete):** Real 2015–16 SportVU `.7z` Warriors ingestion (all 42 archived games), `nba_api` shooter gravity, game-level train/val/test splitter, and animated half-court replay viewer.
- **Week 2 (Complete):** Decomposed Court-Wide EPV model, 5-defender NBA physics environment, Reactive Pass/Shot Brain + drive-lane steering, and Real NBA / Man-to-Man / Switch-All / Naive baselines.
- **Week 3 (Ready — Run `03_week3_mappo_training.ipynb` on Colab Pro L4/A100):** 5-Agent CTDE MAPPO training with BC warm-start, Gravity vs. No-Gravity ablation, physics sanity checks, and emergent basketball tactics analytics.
- **Week 4:** Interactive Hugging Face Space (Real NBA Defense vs. Mitsuha Ghost overlay + live EPV curves & threat rings) and demo launch.
