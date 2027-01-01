"""Build game-level train/val/test splits of 2015-16 Warriors SportVU possessions.

Splits strictly by NBA game (`archive_name` / `game_id`) using a deterministic seed
so possessions from the same game never leak across train, validation, and test sets.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.parse_sportvu import (
    GSW_2015_16_ARCHIVES,
    GSW_TEAM_ID,
    HalfCourtPossession,
    download_warriors_sportvu_games,
    load_possessions_npz,
    save_possessions_npz,
)


def split_archive_names(
    archive_names: Sequence[str] = GSW_2015_16_ARCHIVES,
    num_games: int = 15,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Deterministically select `num_games` archives and split by game into train/val/test."""
    total_avail = len(archive_names)
    k = max(3, min(int(num_games), total_avail))

    pool = list(archive_names)
    rng = random.Random(seed)
    rng.shuffle(pool)
    selected = pool[:k]

    n_train = max(1, int(round(k * train_ratio)))
    n_val = max(1, int(round(k * val_ratio)))
    if n_train + n_val >= k:
        n_val = 1
        n_train = max(1, k - 2)
    n_test = k - n_train - n_val
    if n_test < 1:
        n_test = 1
        n_train = max(1, k - n_val - n_test)

    return {
        "train": sorted(selected[:n_train]),
        "val": sorted(selected[n_train : n_train + n_val]),
        "test": sorted(selected[n_train + n_val :]),
    }


def build_warriors_splits(
    output_dir: Path,
    cache_dir: Optional[Path] = None,
    num_games: int = 15,
    max_possessions_per_game: int = 120,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    force_rebuild: bool = False,
) -> Dict[str, List[HalfCourtPossession]]:
    """Download, parse, and cache game-level train/val/test Warriors possession splits."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_paths = {s: output_dir / f"gsw_{s}.npz" for s in ("train", "val", "test")}
    summary_path = output_dir / "splits_summary.json"

    if not force_rebuild and all(p.exists() for p in split_paths.values()):
        print(f"[cache] Loading existing game-level splits from {output_dir}...")
        loaded = {s: load_possessions_npz(p) for s, p in split_paths.items()}
        for s, items in loaded.items():
            print(f"  - {s:5s}: {len(items)} possessions")
        return loaded

    game_splits = split_archive_names(
        GSW_2015_16_ARCHIVES,
        num_games=num_games,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    datasets: Dict[str, List[HalfCourtPossession]] = {}
    summary: Dict[str, object] = {
        "seed": seed,
        "num_games": sum(len(v) for v in game_splits.values()),
        "max_possessions_per_game": max_possessions_per_game,
        "splits": {},
    }

    for split_name in ("train", "val", "test"):
        archives = game_splits[split_name]
        print(f"\n=== Building '{split_name}' split ({len(archives)} games) ===")
        poss = download_warriors_sportvu_games(
            max_games=len(archives),
            max_possessions=len(archives) * max_possessions_per_game,
            target_team_id=GSW_TEAM_ID,
            cache_dir=cache_dir,
            archive_names=archives,
        )
        save_possessions_npz(poss, split_paths[split_name])
        datasets[split_name] = poss
        avg_dur = (
            sum(p.duration_sec for p in poss) / len(poss) if poss else 0.0
        )
        summary["splits"][split_name] = {
            "num_games": len(archives),
            "games": archives,
            "num_possessions": len(poss),
            "avg_duration_sec": round(avg_dur, 2),
        }

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[ok] Wrote split manifest -> {summary_path}")
    return datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 2015-16 GSW train/val/test SportVU splits.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/splits"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw_sportvu"))
    parser.add_argument("--num-games", type=int, default=15, help="Number of GSW games (3..42).")
    parser.add_argument("--max-per-game", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    build_warriors_splits(
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        num_games=args.num_games,
        max_possessions_per_game=args.max_per_game,
        seed=args.seed,
        force_rebuild=args.force,
    )


if __name__ == "__main__":
    main()
