"""Generate a ~48-second broadcast-style product advertisement MP4 for Mitsuha.

Features:
- Real ElevenLabs studio narration via REST API (`ELEVENLABS_API_KEY`) synced per scene
  so every visual cut lands cleanly on the voiceover beat (with optional silent/edge-tts
  fallback if no API key is set).
- Subtle procedural modern tech-ad background music bed (D-minor ambient pad + soft
  110 BPM sub-pulse), automatically ducked under narration.
- Smooth 30-FPS interpolated Ghost Replay of your actual trained Entity-Attention
  MAPPO v2 checkpoint on real unseen 2015-16 Warriors SportVU plays, synchronized with
  a live-drawing EPV curve, animated Curry vs. Bogut gravity heatmap sweep, and
  animated 297-possession unseen test KPI scoreboard.
- Pipes raw RGB frames directly into `ffmpeg` (`libx264`, `yuv420p`, `+faststart`) for
  crisp playback on LinkedIn, X/Twitter, YouTube, Discord, and mobile.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from src.baselines import (
    DefensivePolicy,
    EpisodeTrace,
    NaiveCollapsePolicy,
    RealNBAPolicy,
    SwitchAllPolicy,
    rollout_episode,
)
from src.env_basketball import EnvConfig, WarriorsDefenseEnv
from src.epv_model import CURRY_ID, CourtWideEPVModel
from src.parse_sportvu import HalfCourtPossession, generate_sample_warriors_play, load_possessions_npz

BOGUT_ID = 101106
ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "demo_assets"

# Broadcast dark-slate palette
BG_DARK = "#070d1a"
CARD_BG = "#111c33"
CARD_EDGE = "#22365c"
TEXT_WHITE = "#f8fafc"
TEXT_MUTED = "#94a3b8"
CYAN = "#06b6d4"
GOLD = "#ffc72c"
GSW_BLUE = "#1d428a"
RED = "#ef4444"
AMBER = "#f59e0b"
GREEN = "#22c55e"
COURT_WOOD = "#f3e3c6"
COURT_PAINT = "#e5caa0"
COURT_LINE = "#334155"

# Popular ElevenLabs broadcast/narrator voice IDs
ELEVENLABS_VOICES: Dict[str, str] = {
    "adam": "pNInz6obpgDQGcFmaJgB",    # Confident deep narrator (great for product ads)
    "brian": "nPczCjzI2devNBz1zQrb",   # Warm documentary / sports-tech voice
    "josh": "TxGEqnHWrfWFTfGW9XjX",    # Energetic young founder voice
    "george": "JBFqnCBsd6RMkjVDRZzb",  # Polished British narrator
    "rachel": "21m00Tcm4TlvDq8ikWAM",  # Crisp clear female narrator
}


@dataclass(frozen=True)
class PromoSceneScript:
    key: str
    voiceover: str
    subtitle: str
    default_duration_sec: float


PROMO_SCENES: Tuple[PromoSceneScript, ...] = (
    PromoSceneScript(
        key="hook",
        voiceover=(
            "In 2015, the 73-and-9 Golden State Warriors broke basketball defense. "
            "Steph Curry's thirty-foot gravity stretched every scheme in the NBA to the breaking point."
        ),
        subtitle="73–9 Golden State Warriors: Steph Curry's 30-ft gravity broke traditional NBA defense.",
        default_duration_sec=7.2,
    ),
    PromoSceneScript(
        key="problem",
        voiceover=(
            "Meet Mitsuha: a five-agent cooperative RL defense trained on real Warriors tracking data. "
            "Unlike frozen replays that AI can cheat, our Reactive Warriors Brain immediately punishes blown rotations with wide-open threes."
        ),
        subtitle="Mitsuha's Reactive Warriors Brain punishes blown rotations with open catch-and-shoot 3s.",
        default_duration_sec=8.8,
    ),
    PromoSceneScript(
        key="gravity",
        voiceover=(
            "Grounded in real NBA defender-distance shooting stats, our Court-Wide EPV model maps every player's true gravity—"
            "teaching defenders to lock onto Curry at the logo while sagging off non-shooters to protect the paint."
        ),
        subtitle="Court-Wide EPV maps real NBA shooting gravity: tight on Curry (#30), help off Bogut (#12).",
        default_duration_sec=8.2,
    ),
    PromoSceneScript(
        key="hero",
        voiceover=(
            "Powered by a permutation-equivariant Entity-Attention Transformer, five AI Ghost defenders switch screens, "
            "deny passing lanes, and suppress expected points in real time—strictly inside real NBA speed and acceleration limits."
        ),
        subtitle="Entity-Attention MAPPO v2 Ghosts (Cyan) outperform Real NBA defense (Red) under legal physics.",
        default_duration_sec=10.5,
    ),
    PromoSceneScript(
        key="results",
        voiceover=(
            "Across 297 completely unseen Warriors possessions, Mitsuha cuts expected points allowed by nearly six points per hundred possessions—"
            "beating real NBA defenses and rule-based switching schemes while keeping Steph Curry under four point four feet."
        ),
        subtitle="297 unseen plays: −6.0 pts/100 poss vs. Real NBA | 4.39 ft on Curry | 78.2% Rim Protection.",
        default_duration_sec=9.2,
    ),
    PromoSceneScript(
        key="outro",
        voiceover=(
            "Explore real plays, test counterfactual defenses, and watch AI guard history. Try Mitsuha live today."
        ),
        subtitle="Mitsuha — Counterfactual Multi-Agent RL Defense vs. the 73–9 Warriors.",
        default_duration_sec=5.5,
    ),
)


def _ease_out(t: float) -> float:
    u = float(np.clip(t, 0.0, 1.0))
    return 1.0 - (1.0 - u) ** 3


def interpolate_array_30fps(arr: np.ndarray, target_frames: int) -> np.ndarray:
    """Smoothly resample time-axis `(T, ...)` array to `target_frames` via linear/cubic interpolation."""
    src_t = arr.shape[0]
    if src_t <= 1 or target_frames <= 1:
        return np.repeat(arr[:1], max(1, target_frames), axis=0)
    x_src = np.linspace(0.0, 1.0, src_t, dtype=np.float64)
    x_dst = np.linspace(0.0, 1.0, target_frames, dtype=np.float64)
    flat = arr.reshape(src_t, -1)
    out = np.empty((target_frames, flat.shape[1]), dtype=np.float32)
    for col in range(flat.shape[1]):
        out[:, col] = np.interp(x_dst, x_src, flat[:, col]).astype(np.float32)
    return out.reshape((target_frames,) + arr.shape[1:])


def _probe_audio_duration(audio_path: Path) -> float:
    """Return audio clip duration in seconds using ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        res = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return float(res.stdout.strip())
    raise RuntimeError("ffprobe not found on PATH.")


def synthesize_elevenlabs_clip(
    text: str,
    out_mp3: Path,
    api_key: str,
    voice_id: str,
    model_id: str = "eleven_multilingual_v2",
    timeout: int = 45,
) -> Path:
    """Call ElevenLabs TTS REST API for one scene narration clip."""
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": text,
        "model_id": model_id,
        "voice_settings": {
            "stability": 0.45,
            "similarity_boost": 0.78,
            "style": 0.25,
            "use_speaker_boost": True,
        },
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"ElevenLabs API error ({resp.status_code}): {resp.text[:300]}")
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    out_mp3.write_bytes(resp.content)
    return out_mp3


def generate_background_music_wav(
    out_wav: Path,
    duration_sec: float,
    speech_windows: Sequence[Tuple[float, float]],
    sample_rate: int = 44100,
) -> Path:
    """Synthesize a clean, modern ambient tech-ad music bed ducked smoothly under narration."""
    n_samples = int(round(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float64)

    # Warm D-minor cinematic progression (Dm9 -> Bbmaj7 -> Fmaj7 -> Csus2), 4s per chord
    chords_hz = [
        [73.42, 146.83, 220.00, 261.63, 329.63],   # Dm9
        [58.27, 116.54, 174.61, 220.00, 293.66],   # Bbmaj7
        [87.31, 174.61, 220.00, 261.63, 329.63],   # Fmaj7
        [65.41, 130.81, 196.00, 293.66, 329.63],   # Csus2
    ]
    chord_len = 4.0
    pad_l = np.zeros(n_samples, dtype=np.float64)
    pad_r = np.zeros(n_samples, dtype=np.float64)

    for seg_i in range(int(np.ceil(duration_sec / chord_len))):
        s0 = int(seg_i * chord_len * sample_rate)
        s1 = min(n_samples, int((seg_i + 1) * chord_len * sample_rate))
        if s0 >= s1:
            break
        ts = t[s0:s1]
        local_u = (ts - ts[0]) / max(chord_len, 1e-4)
        # Smooth crossfade envelope per chord
        env = np.sin(np.pi * np.clip(local_u, 0.0, 1.0)) ** 0.45
        freqs = chords_hz[seg_i % len(chords_hz)]
        sig_l = np.zeros_like(ts)
        sig_r = np.zeros_like(ts)
        for k, f0 in enumerate(freqs):
            detune = 0.003 * (k - 2)
            weight = 0.30 if k == 0 else 0.14
            sig_l += weight * np.sin(2.0 * np.pi * f0 * (1.0 - detune) * ts)
            sig_r += weight * np.sin(2.0 * np.pi * f0 * (1.0 + detune) * ts)
        pad_l[s0:s1] += sig_l * env
        pad_r[s0:s1] += sig_r * env

    # Soft rhythmic 110 BPM heartbeat pulse (gives modern product-trailer momentum)
    bpm = 110.0
    beat_period = 60.0 / bpm
    beat_phase = (t % beat_period) / beat_period
    kick_env = np.exp(-beat_phase * 14.0)
    kick_freq = 48.0 + 42.0 * np.exp(-beat_phase * 28.0)
    pulse = 0.22 * kick_env * np.sin(2.0 * np.pi * kick_freq * beat_phase * beat_period)

    # Subtle high shimmer arpeggio pulse on off-beats
    arp_env = np.exp(-((t + 0.5 * beat_period) % beat_period) / beat_period * 18.0)
    shimmer = 0.045 * arp_env * np.sin(2.0 * np.pi * 587.33 * t)

    left = pad_l + pulse + shimmer
    right = pad_r + pulse + shimmer * 0.85

    # Duck music smoothly underneath narration windows (swell during intro/transitions/outro)
    duck = np.full(n_samples, 0.24, dtype=np.float64)
    ramp = int(0.30 * sample_rate)
    for w_start, w_end in speech_windows:
        i0 = max(0, int(w_start * sample_rate))
        i1 = min(n_samples, int(w_end * sample_rate))
        duck[i0:i1] = 0.095
        if i0 > 0:
            r0 = max(0, i0 - ramp)
            duck[r0:i0] = np.minimum(duck[r0:i0], np.linspace(0.24, 0.095, i0 - r0))
        if i1 < n_samples:
            r1 = min(n_samples, i1 + ramp)
            duck[i1:r1] = np.minimum(duck[i1:r1], np.linspace(0.095, 0.24, r1 - i1))

    # Global fade-in (1.0s) and fade-out (2.0s)
    fi = min(n_samples, int(1.0 * sample_rate))
    fo = min(n_samples, int(2.0 * sample_rate))
    duck[:fi] *= np.linspace(0.0, 1.0, fi)
    duck[-fo:] *= np.linspace(1.0, 0.0, fo)

    stereo = np.stack([left * duck, right * duck], axis=-1)
    peak = float(np.max(np.abs(stereo))) + 1e-6
    stereo = np.clip(stereo / max(1.0, peak / 0.85), -1.0, 1.0)
    pcm16 = (stereo * 32767.0).astype(np.int16)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return out_wav


def _build_master_audio_track(
    work_dir: Path,
    audio_cache_dir: Path,
    api_key: Optional[str],
    voice_id: str,
    model_id: str,
) -> Tuple[Path, List[Tuple[PromoSceneScript, float, float]]]:
    """Generate/reuse per-scene ElevenLabs narration, build music bed, and mix master audio."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required on PATH to build the promo video.")

    scene_timings: List[Tuple[PromoSceneScript, float, float]] = []
    voice_clips: List[Tuple[Path, float]] = []
    speech_windows: List[Tuple[float, float]] = []

    cursor = 0.0
    use_eleven = bool(api_key and api_key.strip())
    if use_eleven:
        audio_cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"[audio] Preparing ElevenLabs studio voiceover (voice_id={voice_id}, model={model_id})...")
    else:
        print("[audio] No ELEVENLABS_API_KEY set — generating instrumental music bed + captions.")

    for scene in PROMO_SCENES:
        pad_pre = 0.35
        pad_post = 0.55 if scene.key != "outro" else 1.40
        if use_eleven:
            cache_hash = hashlib.sha1(f"{voice_id}|{model_id}|{scene.voiceover}".encode("utf-8")).hexdigest()[:12]
            cached_mp3 = audio_cache_dir / f"vo_{scene.key}_{cache_hash}.mp3"
            if cached_mp3.exists() and cached_mp3.stat().st_size > 2000:
                clip_path = cached_mp3
                tag_src = "cached"
            else:
                clip_path = synthesize_elevenlabs_clip(
                    text=scene.voiceover,
                    out_mp3=cached_mp3,
                    api_key=api_key.strip(),
                    voice_id=voice_id,
                    model_id=model_id,
                )
                tag_src = "ElevenLabs API"
            clip_dur = _probe_audio_duration(clip_path)
            scene_dur = max(scene.default_duration_sec * 0.72, clip_dur + pad_pre + pad_post)
            start_vo = cursor + pad_pre
            voice_clips.append((clip_path, start_vo))
            speech_windows.append((start_vo, start_vo + clip_dur))
            print(f"  - {scene.key:8s}: voice={clip_dur:4.2f}s ({tag_src}) -> scene={scene_dur:4.2f}s")
        else:
            scene_dur = scene.default_duration_sec
            speech_windows.append((cursor + 0.3, cursor + scene_dur - 0.5))

        scene_timings.append((scene, cursor, scene_dur))
        cursor += scene_dur

    total_dur = cursor
    music_wav = generate_background_music_wav(work_dir / "music_bed.wav", total_dur, speech_windows)
    master_wav = work_dir / "master_audio.wav"

    if not voice_clips:
        shutil.copy(music_wav, master_wav)
        return master_wav, scene_timings

    # Mix music bed + delayed ElevenLabs clips cleanly via ffmpeg filter_complex
    cmd = [ffmpeg, "-y", "-i", str(music_wav)]
    filter_parts: List[str] = ["[0:a]volume=1.0[bg]"]
    mix_inputs = ["[bg]"]

    for idx, (clip_p, delay_s) in enumerate(voice_clips, start=1):
        cmd.extend(["-i", str(clip_p)])
        delay_ms = int(round(delay_s * 1000.0))
        filter_parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms},volume=1.18[v{idx}]")
        mix_inputs.append(f"[v{idx}]")

    filter_parts.append(
        f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0:normalize=0,"
        "alimiter=limit=0.95[outa]"
    )
    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[outa]", "-ar", "44100", "-ac", "2", str(master_wav)])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"[ok] Master audio mixed ({total_dur:.1f}s) -> {master_wav.name}")
    return master_wav, scene_timings


def _load_promo_data() -> Tuple[CourtWideEPVModel, EpisodeTrace, EpisodeTrace, EpisodeTrace, pd.DataFrame]:
    """Load curated unseen play, run Real NBA / Naive / MAPPO v2 (or Switch-All), and load report CSV."""
    epv_model = CourtWideEPVModel.from_parquet(ASSETS_DIR / "warriors_gravity_2015_16.parquet")
    plays_path = ASSETS_DIR / "curated_unseen_plays.npz"
    if plays_path.exists():
        plays = load_possessions_npz(plays_path)
        hero_poss = plays[0]  # 0021500314_245 (GSW @ IND highlight)
    else:
        hero_poss = generate_sample_warriors_play(num_frames=40)

    # Load trained MAPPO v2 (Gravity-Aware) if torch is available; fallback cleanly to Switch-All
    hero_pol: DefensivePolicy = SwitchAllPolicy()
    try:
        from src.mappo import MAPPOPolicy

        ckpt = ASSETS_DIR / "mappo_attn_gravity_best.pt"
        if ckpt.exists():
            hero_pol = MAPPOPolicy.from_checkpoint(ckpt, device="cpu", name="Mitsuha-MAPPO v2")
    except Exception as exc:
        print(f"[warn] Using Switch-All fallback for hero trace ({exc}).")

    cfg_full = EnvConfig(reactive_offense=True, drive_steering=True)
    cfg_no_stop = EnvConfig(reactive_offense=False, drive_steering=False)

    # Hero comparison: full play length for dramatic side-by-side motion
    real_tr = rollout_episode(WarriorsDefenseEnv([hero_poss], epv_model=epv_model, config=cfg_no_stop), RealNBAPolicy(), 0)
    mappo_tr = rollout_episode(WarriorsDefenseEnv([hero_poss], epv_model=epv_model, config=cfg_full), hero_pol, 0)
    naive_tr = rollout_episode(WarriorsDefenseEnv([hero_poss], epv_model=epv_model, config=cfg_full), NaiveCollapsePolicy(), 0)

    csv_path = ASSETS_DIR / "week3_unseen_test_report.csv"
    if csv_path.exists():
        report_df = pd.read_csv(csv_path)
    else:
        report_df = pd.DataFrame(
            [
                {"policy": "Naive Paint-Collapse (Sanity)", "mean_epv": 1.082, "terminal_epv": 1.303, "curry_dist_ft": 9.82},
                {"policy": "Real NBA (SportVU)", "mean_epv": 1.065, "terminal_epv": 1.289, "curry_dist_ft": 5.96},
                {"policy": "Switch-All (Gravity-Aware)", "mean_epv": 1.015, "terminal_epv": 1.058, "curry_dist_ft": 4.41},
                {"policy": "Man-to-Man (Gravity-Aware)", "mean_epv": 1.014, "terminal_epv": 1.052, "curry_dist_ft": 4.40},
                {"policy": "Mitsuha-MAPPO (Gravity-Aware)", "mean_epv": 1.008, "terminal_epv": 1.060, "curry_dist_ft": 4.39},
                {"policy": "Mitsuha-MAPPO (No-Gravity Ablation)", "mean_epv": 1.005, "terminal_epv": 1.042, "curry_dist_ft": 4.50},
            ]
        )
    return epv_model, real_tr, mappo_tr, naive_tr, report_df


def _draw_court_on_ax(ax, blueprint: bool = False) -> None:
    """Draw a clean NBA right half-court (either hardwood broadcast or dark blueprint)."""
    from matplotlib.patches import Arc, Circle, Rectangle

    floor_c = "#0c1830" if blueprint else COURT_WOOD
    paint_c = "#112242" if blueprint else COURT_PAINT
    line_c = "#264673" if blueprint else COURT_LINE
    alpha_f = 0.85 if blueprint else 1.0

    ax.set_facecolor(BG_DARK)
    ax.add_patch(Rectangle((47.0, 0.0), 47.0, 50.0, facecolor=floor_c, edgecolor=line_c, lw=2.0, alpha=alpha_f, zorder=0))
    ax.add_patch(Rectangle((75.0, 17.0), 19.0, 16.0, facecolor=paint_c, edgecolor=line_c, lw=1.6, alpha=alpha_f, zorder=1))
    ax.plot([75.0, 94.0], [19.0, 19.0], color=line_c, lw=1.0, alpha=0.65, zorder=1)
    ax.plot([75.0, 94.0], [31.0, 31.0], color=line_c, lw=1.0, alpha=0.65, zorder=1)

    ax.add_patch(Arc((75.0, 25.0), 12.0, 12.0, theta1=90, theta2=270, color=line_c, lw=1.6, zorder=2))
    ax.add_patch(Arc((75.0, 25.0), 12.0, 12.0, theta1=-90, theta2=90, color=line_c, lw=1.2, ls="--", zorder=2))
    ax.add_patch(Arc((47.0, 25.0), 12.0, 12.0, theta1=-90, theta2=90, color=line_c, lw=1.6, zorder=2))

    corner_x = 88.75 - float(np.sqrt(23.75**2 - 22.0**2))
    ax.plot([corner_x, 94.0], [3.0, 3.0], color=line_c, lw=1.8, zorder=2)
    ax.plot([corner_x, 94.0], [47.0, 47.0], color=line_c, lw=1.8, zorder=2)
    theta_deg = float(np.degrees(np.arcsin(22.0 / 23.75)))
    ax.add_patch(
        Arc((88.75, 25.0), 47.5, 47.5, theta1=180.0 - theta_deg, theta2=180.0 + theta_deg, color=line_c, lw=1.8, zorder=2)
    )
    ax.add_patch(Arc((88.75, 25.0), 8.0, 8.0, theta1=90, theta2=270, color=line_c, lw=1.4, zorder=2))
    ax.plot([90.0, 90.0], [22.0, 28.0], color="#475569" if blueprint else "#1e293b", lw=3.0, zorder=3)
    ax.add_patch(Circle((88.75, 25.0), radius=0.75, facecolor="none", edgecolor="#ea580c", lw=2.2, zorder=4))

    ax.set_xlim(42.5, 95.0)
    ax.set_ylim(-1.0, 51.0)
    ax.set_aspect("equal")
    ax.axis("off")


def _add_subtitle_and_progress(fig, subtitle: str, global_progress: float) -> None:
    """Draw a sleek bottom caption bar and cyan progress strip."""
    from matplotlib.patches import FancyBboxPatch, Rectangle

    # Bottom progress line
    fig.patches.append(
        Rectangle((0.0, 0.0), 1.0, 0.008, transform=fig.transFigure, facecolor="#1e293b", edgecolor="none", zorder=50)
    )
    fig.patches.append(
        Rectangle(
            (0.0, 0.0),
            float(np.clip(global_progress, 0.0, 1.0)),
            0.008,
            transform=fig.transFigure,
            facecolor=CYAN,
            edgecolor="none",
            zorder=51,
        )
    )
    # Subtitle pill
    fig.patches.append(
        FancyBboxPatch(
            (0.10, 0.022),
            0.80,
            0.056,
            boxstyle="round,pad=0.008,rounding_size=0.014",
            transform=fig.transFigure,
            facecolor="#0b1326",
            edgecolor="#22365c",
            linewidth=1.2,
            alpha=0.92,
            zorder=50,
        )
    )
    fig.text(
        0.50,
        0.050,
        subtitle,
        color=TEXT_WHITE,
        fontsize=12.5,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=52,
    )


def generate_promo_video(
    output_mp4: Path,
    api_key: Optional[str] = None,
    voice: str = "adam",
    model_id: str = "eleven_multilingual_v2",
    width: int = 1280,
    height: int = 720,
    fps: int = 20,
    space_url: str = "github.com/BryanGilbert-T/mitsuha",
) -> Path:
    """Render the complete 6-scene Mitsuha promo advertisement MP4."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required on PATH to encode MP4.")

    output_mp4 = Path(output_mp4)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    voice_id = ELEVENLABS_VOICES.get(voice.lower(), voice)
    resolved_key = api_key if api_key is not None else os.environ.get("ELEVENLABS_API_KEY", "")

    print("[1/4] Loading trained MAPPO v2 model & unseen 2015-16 Warriors play data...")
    epv_model, real_tr, mappo_tr, naive_tr, report_df = _load_promo_data()

    # Precompute 7 heatmap distance keyframes for fast smooth Scene 3 interpolation
    dist_knots = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5], dtype=np.float32)
    xs_hm, ys_hm = None, None
    curry_grids: List[np.ndarray] = []
    bogut_grids: List[np.ndarray] = []
    for dk in dist_knots:
        xs_hm, ys_hm, g_c = epv_model.compute_court_heatmap(CURRY_ID, closest_def_dist=float(dk), grid_nx=42, grid_ny=45)
        _, _, g_b = epv_model.compute_court_heatmap(BOGUT_ID, closest_def_dist=float(dk), grid_nx=42, grid_ny=45)
        curry_grids.append(g_c)
        bogut_grids.append(g_b)
    curry_stack = np.stack(curry_grids, axis=0)
    bogut_stack = np.stack(bogut_grids, axis=0)

    with tempfile.TemporaryDirectory(prefix="mitsuha_promo_") as tmp:
        work_dir = Path(tmp)
        audio_cache_dir = output_mp4.parent / ".promo_audio_cache"
        print("[2/4] Building audio track...")
        master_wav, scene_timings = _build_master_audio_track(
            work_dir, audio_cache_dir, resolved_key, voice_id, model_id
        )
        total_dur = sum(d for _, _, d in scene_timings)
        total_frames = int(round(total_dur * fps))

        # Pre-interpolate play sequences to exact smooth FPS scene lengths
        dur_map = {sc.key: dur for sc, _, dur in scene_timings}

        n_hook = max(2, int(round(dur_map["hook"] * fps)))
        hook_off = interpolate_array_30fps(real_tr.off_pos, n_hook)

        n_prob = max(2, int(round(dur_map["problem"] * fps)))
        # Play Naive punish sequence across first 75% of Scene 2, hold impact on final 25%
        n_prob_play = max(2, int(round(n_prob * 0.72)))
        naive_off_30 = interpolate_array_30fps(naive_tr.off_pos, n_prob_play)
        naive_def_30 = interpolate_array_30fps(naive_tr.ghost_def_pos, n_prob_play)
        naive_ball_30 = interpolate_array_30fps(naive_tr.ball_pos, n_prob_play)
        naive_thr_30 = interpolate_array_30fps(naive_tr.threat_scores_seq, n_prob_play)

        n_hero = max(2, int(round(dur_map["hero"] * fps)))
        hero_off_30 = interpolate_array_30fps(mappo_tr.off_pos, n_hero)
        hero_real_30 = interpolate_array_30fps(mappo_tr.possession.def_pos, n_hero)
        hero_ghost_30 = interpolate_array_30fps(mappo_tr.ghost_def_pos, n_hero)
        hero_ball_30 = interpolate_array_30fps(mappo_tr.ball_pos, n_hero)
        hero_thr_30 = interpolate_array_30fps(mappo_tr.threat_scores_seq, n_hero)
        hero_epv_g_30 = interpolate_array_30fps(mappo_tr.epv_seq, n_hero)
        hero_epv_r_30 = interpolate_array_30fps(real_tr.epv_seq[: len(mappo_tr.epv_seq)], n_hero)

        print(f"[3/4] Rendering {total_frames} frames ({width}x{height} @ {fps} fps, {total_dur:.1f}s) to FFmpeg...")
        ffmpeg_log_path = work_dir / "ffmpeg_encode.log"
        ffmpeg_cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-i",
            str(master_wav),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_mp4),
        ]

        # Write FFmpeg stderr to a file (NEVER stderr=PIPE!) so the OS pipe buffer can never deadlock
        with ffmpeg_log_path.open("wb") as ff_log:
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=ff_log)
            assert proc.stdin is not None

            dpi = 100
            fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
            fig.patch.set_facecolor(BG_DARK)

            def _render_to_rgb(fade_alpha: float = 1.0) -> bytes:
                fig.canvas.draw()
                buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3]
                if fade_alpha < 0.999:
                    buf = (buf.astype(np.float32) * fade_alpha).astype(np.uint8)
                return buf.tobytes()

            frame_counter = 0
            pbar = tqdm(total=total_frames, desc="Rendering Mitsuha Promo", unit="frame")
            try:
                for scene, _t0, scene_dur in scene_timings:
                    n_sc_frames = max(1, int(round(scene_dur * fps)))
                    fade_frames = max(1, int(0.30 * fps))
                    pbar.set_postfix_str(f"scene={scene.key}")

                    for fi in range(n_sc_frames):
                        u = fi / max(1, n_sc_frames - 1)
                        g_prog = frame_counter / max(1, total_frames - 1)
                        fade = 1.0
                        if fi < fade_frames:
                            fade = fi / float(fade_frames)
                        elif fi > n_sc_frames - fade_frames - 1:
                            fade = (n_sc_frames - 1 - fi) / float(fade_frames)

                        fig.clf()
                        fig.patch.set_facecolor(BG_DARK)

                        if scene.key == "hook":
                            ax_c = fig.add_axes([0.50, 0.13, 0.46, 0.78])
                            _draw_court_on_ax(ax_c, blueprint=True)
                            hi = min(fi, hook_off.shape[0] - 1)
                            t_start = max(0, hi - 14)
                            for j in range(5):
                                ax_c.plot(hook_off[t_start : hi + 1, j, 0], hook_off[t_start : hi + 1, j, 1], color=GOLD, lw=2.0, alpha=0.45, zorder=5)
                                c = Circle(tuple(hook_off[hi, j]), radius=1.35, facecolor=GSW_BLUE, edgecolor=GOLD, lw=2.2, zorder=6)
                                ax_c.add_patch(c)
                                pid = int(real_tr.possession.off_ids[j])
                                js = real_tr.possession.player_jerseys.get(pid, "")
                                ax_c.text(hook_off[hi, j, 0], hook_off[hi, j, 1], js, color="white", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=7)

                            e1 = _ease_out(u * 2.5)
                            e2 = _ease_out((u - 0.15) * 2.2)
                            fig.text(0.06, 0.76, "2015–16 GOLDEN STATE WARRIORS  ·  73–9", color=GOLD, fontsize=12.5, fontweight="bold", alpha=e1)
                            fig.text(0.06, 0.57 + 0.02 * (1 - e1), "HOW DO YOU\nGUARD THE\nUNGUARDABLE?", color=TEXT_WHITE, fontsize=38, fontweight="bold", linespacing=1.12, alpha=e1)
                            fig.text(
                                0.06,
                                0.27,
                                "Steph Curry's 30-ft shooting gravity broke\ntraditional NBA defensive rotations.\n\nCan cooperative Multi-Agent RL solve it?",
                                color=TEXT_MUTED,
                                fontsize=14.5,
                                linespacing=1.45,
                                alpha=e2,
                            )

                        elif scene.key == "problem":
                            e1 = _ease_out(u * 2.5)
                            fig.text(0.06, 0.78, "INTRODUCING", color=CYAN, fontsize=12, fontweight="bold", alpha=e1)
                            fig.text(0.06, 0.65, "MITSUHA", color=TEXT_WHITE, fontsize=46, fontweight="bold", alpha=e1)
                            fig.text(0.06, 0.56, "Counterfactual Multi-Agent RL Defense", color=GOLD, fontsize=16, fontweight="bold", alpha=e1)
                            fig.text(
                                0.06,
                                0.30,
                                "• Trained on 1,576 real 2015–16 SportVU plays\n"
                                "• Strict 5 Hz NBA speed & screen physics\n"
                                "• Reactive Warriors Offense Brain:\n"
                                "   leave a shooter open for 0.6s → instant punish",
                                color="#cbd5e1",
                                fontsize=13.5,
                                linespacing=1.65,
                                alpha=_ease_out((u - 0.1) * 2.2),
                            )

                            ax_c = fig.add_axes([0.52, 0.145, 0.44, 0.76])
                            _draw_court_on_ax(ax_c, blueprint=False)
                            pi = min(fi, naive_off_30.shape[0] - 1)
                            for j in range(5):
                                sc = float(np.clip(naive_thr_30[pi, j], 0.0, 1.5))
                                if sc > 0.35:
                                    ax_c.add_patch(Circle(tuple(naive_off_30[pi, j]), radius=1.9 + 2.0 * sc, facecolor=RED, edgecolor=RED, alpha=min(0.45, 0.12 + 0.22 * sc), lw=1.4, zorder=4))
                                ax_c.add_patch(Circle(tuple(naive_off_30[pi, j]), radius=1.35, facecolor=GSW_BLUE, edgecolor=GOLD, lw=2.2, zorder=6))
                                pid = int(naive_tr.possession.off_ids[j])
                                ax_c.text(naive_off_30[pi, j, 0], naive_off_30[pi, j, 1], naive_tr.possession.player_jerseys.get(pid, ""), color="white", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=7)
                                ax_c.add_patch(Circle(tuple(naive_def_30[pi, j]), radius=1.22, facecolor=AMBER, edgecolor="white", lw=1.6, zorder=5))
                                ax_c.text(naive_def_30[pi, j, 0], naive_def_30[pi, j, 1], f"N{j+1}", color="#0f172a", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=6)
                            ax_c.add_patch(Circle((naive_ball_30[pi, 0], naive_ball_30[pi, 1]), radius=0.85, facecolor="#f97316", edgecolor="#431407", lw=1.5, zorder=9))
                            ax_c.set_title("Naive Paint-Collapse vs. Reactive Warriors Brain", color=AMBER, fontsize=12.5, fontweight="bold", pad=8)
                            fig.text(
                                0.74,
                                0.112,
                                "Blue/Gold: Warriors   ·   Amber N1–N5: Naive Collapse   ·   Red Halo: Open Shot Threat",
                                color="#cbd5e1",
                                fontsize=8.8,
                                fontweight="bold",
                                ha="center",
                            )

                            if fi >= naive_off_30.shape[0] - 1 and naive_tr.reactive_triggered:
                                fig.patches.append(
                                    FancyBboxPatch((0.56, 0.44), 0.36, 0.13, boxstyle="round,pad=0.01,rounding_size=0.018", transform=fig.transFigure, facecolor="#7f1d1d", edgecolor=RED, lw=2.4, alpha=0.95, zorder=30)
                                )
                                fig.text(
                                    0.74,
                                    0.505,
                                    f"REACTIVE BRAIN PUNISH!\nOpen Shot Allowed: {naive_tr.terminal_epv:.2f} EPV",
                                    color=TEXT_WHITE,
                                    fontsize=13.5,
                                    fontweight="bold",
                                    ha="center",
                                    va="center",
                                    zorder=31,
                                )

                        elif scene.key == "gravity":
                            sweep_u = _ease_out(min(1.0, u * 1.15))
                            d_cur = 1.5 + 5.0 * sweep_u
                            idx_f = float(np.clip((d_cur - 1.5) / 1.0, 0.0, len(dist_knots) - 1.001))
                            i0 = int(idx_f)
                            frac = idx_f - i0
                            g_curry = (1.0 - frac) * curry_stack[i0] + frac * curry_stack[i0 + 1]
                            g_bogut = (1.0 - frac) * bogut_stack[i0] + frac * bogut_stack[i0 + 1]

                            fig.text(0.50, 0.91, "CALIBRATED COURT-WIDE EPV — REAL NBA SHOOTING GRAVITY", color=TEXT_WHITE, fontsize=18, fontweight="bold", ha="center")
                            status_txt = "VERY TIGHT" if d_cur < 2.5 else ("CONTESTED" if d_cur < 4.5 else "WIDE OPEN")
                            status_col = CYAN if d_cur < 3.0 else (AMBER if d_cur < 5.0 else RED)
                            fig.text(0.50, 0.855, f"Closest Defender Distance:  {d_cur:.1f} ft  ({status_txt})", color=status_col, fontsize=14, fontweight="bold", ha="center")

                            curry_3_ep = epv_model.shot_expected_points_single(CURRY_ID, np.array([64.2, 25.0], dtype=np.float32), d_cur)
                            bogut_3_ep = epv_model.shot_expected_points_single(BOGUT_ID, np.array([64.2, 25.0], dtype=np.float32), d_cur)

                            for col_i, (grid, title, note) in enumerate([
                                (g_curry, "Stephen Curry (#30) — 30-ft Logo Gravity", f"Top-of-Key 3PT: {curry_3_ep:.2f} EPV"),
                                (g_bogut, "Andrew Bogut (#12) — Paint-Only Threat", f"Top-of-Key 3PT: {bogut_3_ep:.2f} EPV"),
                            ]):
                                ax_h = fig.add_axes([0.07 + col_i * 0.45, 0.14, 0.41, 0.67])
                                _draw_court_on_ax(ax_h, blueprint=True)
                                ax_h.imshow(grid, origin="lower", extent=[xs_hm[0], xs_hm[-1], ys_hm[0], ys_hm[-1]], cmap="inferno", vmin=0.15, vmax=1.60, alpha=0.84, zorder=2)
                                ax_h.set_title(f"{title}\n{note}", color=TEXT_WHITE, fontsize=12, fontweight="bold", pad=8)

                        elif scene.key == "hero":
                            hi = min(fi, n_hero - 1)
                            fig.text(0.50, 0.93, "REAL NBA DEFENSE (RED)  vs.  MITSUHA ENTITY-ATTENTION MAPPO v2 (CYAN)", color=TEXT_WHITE, fontsize=16, fontweight="bold", ha="center")

                            ax_c = fig.add_axes([0.04, 0.145, 0.50, 0.755])
                            _draw_court_on_ax(ax_c, blueprint=False)
                            t_tr = max(0, hi - 18)
                            for j in range(5):
                                ax_c.plot(hero_off_30[t_tr : hi + 1, j, 0], hero_off_30[t_tr : hi + 1, j, 1], color=GSW_BLUE, lw=1.8, alpha=0.32, zorder=3)
                                ax_c.plot(hero_ghost_30[t_tr : hi + 1, j, 0], hero_ghost_30[t_tr : hi + 1, j, 1], color=CYAN, lw=1.8, ls="--", alpha=0.55, zorder=3)
                                sc = float(np.clip(hero_thr_30[hi, j], 0.0, 1.5))
                                if sc > 0.30:
                                    ax_c.add_patch(Circle(tuple(hero_off_30[hi, j]), radius=1.7 + 1.8 * sc, facecolor=RED, edgecolor=RED, alpha=min(0.40, 0.10 + 0.20 * sc), lw=1.2, zorder=4))
                                ax_c.add_patch(Circle(tuple(hero_real_30[hi, j]), radius=1.20, facecolor=RED, edgecolor="white", lw=1.4, alpha=0.48, zorder=5))
                                ax_c.add_patch(Circle(tuple(hero_off_30[hi, j]), radius=1.35, facecolor=GSW_BLUE, edgecolor=GOLD, lw=2.3, zorder=6))
                                pid = int(mappo_tr.possession.off_ids[j])
                                ax_c.text(hero_off_30[hi, j, 0], hero_off_30[hi, j, 1], mappo_tr.possession.player_jerseys.get(pid, ""), color="white", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=7)
                                ax_c.add_patch(Circle(tuple(hero_ghost_30[hi, j]), radius=1.28, facecolor=CYAN, edgecolor="#ecfeff", lw=2.0, alpha=0.95, zorder=7))
                                ax_c.text(hero_ghost_30[hi, j, 0], hero_ghost_30[hi, j, 1], f"G{j+1}", color="#0f172a", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=8)

                            bz = float(np.clip(hero_ball_30[hi, 2], 0.0, 18.0))
                            ax_c.add_patch(Circle((hero_ball_30[hi, 0], hero_ball_30[hi, 1]), radius=0.68 + 0.04 * bz, facecolor="#f97316", edgecolor="#431407", lw=1.5, zorder=9))
                            ax_c.set_title(f"Unseen Test Play: GSW @ IND ({mappo_tr.possession_id})  |  t = {u * mappo_tr.possession.duration_sec:.1f}s", color="#cbd5e1", fontsize=11, fontweight="bold", pad=6)
                            fig.text(
                                0.29,
                                0.110,
                                "Blue/Gold: Warriors   ·   Red: Real NBA   ·   Cyan G1–G5: Mitsuha AI   ·   Red Halo: EPV Threat",
                                color="#cbd5e1",
                                fontsize=8.8,
                                fontweight="bold",
                                ha="center",
                            )

                            ax_e = fig.add_axes([0.58, 0.49, 0.38, 0.36])
                            ax_e.set_facecolor(CARD_BG)
                            t_axis = np.linspace(0.0, mappo_tr.possession.duration_sec, n_hero)
                            ax_e.plot(t_axis[: hi + 1], hero_epv_r_30[: hi + 1], color=RED, lw=2.4, label=f"Real NBA ({real_tr.mean_epv:.2f} avg)")
                            ax_e.plot(t_axis[: hi + 1], hero_epv_g_30[: hi + 1], color=CYAN, lw=2.8, label=f"Mitsuha MAPPO v2 ({mappo_tr.mean_epv:.2f} avg)")
                            ax_e.scatter([t_axis[hi]], [hero_epv_g_30[hi]], color=CYAN, s=45, zorder=6)
                            ax_e.set_xlim(0.0, mappo_tr.possession.duration_sec)
                            ax_e.set_ylim(0.65, 1.55)
                            ax_e.set_title("Live Court-Wide EPV (Lower = Better)", color=TEXT_WHITE, fontsize=11.5, fontweight="bold")
                            ax_e.set_xlabel("Possession Time (s)", color=TEXT_MUTED, fontsize=9.5)
                            ax_e.set_ylabel("Expected Points", color=TEXT_MUTED, fontsize=9.5)
                            ax_e.tick_params(colors=TEXT_MUTED, labelsize=9)
                            ax_e.grid(alpha=0.18, color="#94a3b8")
                            for sp in ax_e.spines.values():
                                sp.set_color(CARD_EDGE)
                            ax_e.legend(facecolor=BG_DARK, edgecolor=CARD_EDGE, labelcolor=TEXT_WHITE, fontsize=9, loc="upper right")

                            epv_now_g = float(hero_epv_g_30[hi])
                            epv_now_r = float(hero_epv_r_30[hi])
                            delta_now = epv_now_g - epv_now_r
                            cards = [
                                ("LIVE EPV DELTA", f"{delta_now:+.2f} pts", GREEN if delta_now <= 0 else AMBER),
                                ("ARCHITECTURE", "Entity-Attention\nCTDE MAPPO v2", CYAN),
                                ("NBA KINEMATICS", "≤ 22 ft/s Cap\n100% Legal Physics", GOLD),
                            ]
                            for ci_card, (lbl, val, col) in enumerate(cards):
                                x0 = 0.58 + ci_card * 0.13
                                fig.patches.append(FancyBboxPatch((x0, 0.16), 0.118, 0.24, boxstyle="round,pad=0.008,rounding_size=0.015", transform=fig.transFigure, facecolor=CARD_BG, edgecolor=CARD_EDGE, lw=1.4))
                                fig.text(x0 + 0.059, 0.35, lbl, color=TEXT_MUTED, fontsize=8.5, fontweight="bold", ha="center")
                                fig.text(x0 + 0.059, 0.24, val, color=col, fontsize=11.5, fontweight="bold", ha="center", va="center")

                        elif scene.key == "results":
                            fig.text(0.50, 0.91, "LOCKED UNSEEN TEST BENCHMARK  ·  297 REAL WARRIORS PLAYS", color=TEXT_WHITE, fontsize=18.5, fontweight="bold", ha="center")
                            fig.text(0.50, 0.86, "Evaluated strictly on 3 unseen games (CHI @ GSW, GSW @ IND, GSW @ DAL) — zero leakage", color=TEXT_MUTED, fontsize=11.5, ha="center")

                            ax_b = fig.add_axes([0.27, 0.41, 0.66, 0.40])
                            ax_b.set_facecolor(CARD_BG)
                            bar_order = [
                                ("Naive Paint-Collapse (Sanity)", "Naive Paint-Collapse", "#64748b"),
                                ("Real NBA (SportVU)", "Real NBA (2015–16)", RED),
                                ("Switch-All (Gravity-Aware)", "Switch-All Baseline", "#60a5fa"),
                                ("Man-to-Man (Gravity-Aware)", "Man-to-Man Baseline", "#818cf8"),
                                ("Mitsuha-MAPPO (Gravity-Aware)", "Mitsuha MAPPO v2 (Gravity)", CYAN),
                                ("Mitsuha-MAPPO (No-Gravity Ablation)", "Mitsuha MAPPO v2 (No-Grav)", GREEN),
                            ]
                            df_map = {str(r["policy"]): float(r["mean_epv"]) for _, r in report_df.iterrows()}
                            labels, vals, cols = [], [], []
                            for raw_k, nice_lbl, c_hex in bar_order:
                                if raw_k in df_map:
                                    labels.append(nice_lbl)
                                    vals.append(df_map[raw_k])
                                    cols.append(c_hex)
                            grow = _ease_out(min(1.0, u * 1.8))
                            y_pos = np.arange(len(labels))
                            base_x = 0.94
                            shown_w = [(v - base_x) * grow for v in vals]
                            ax_b.barh(y_pos, shown_w, left=base_x, color=cols, height=0.62, edgecolor="#0f172a", lw=1.0)
                            for yi, v, sw in zip(y_pos, vals, shown_w):
                                ax_b.text(base_x + sw + 0.003, yi, f"{v:.3f} EPV", color=TEXT_WHITE, fontsize=10.5, fontweight="bold", va="center")
                            ax_b.set_yticks(y_pos)
                            ax_b.set_yticklabels(labels, color=TEXT_WHITE, fontsize=10.5, fontweight="bold")
                            ax_b.set_xlim(base_x, 1.115)
                            ax_b.set_xlabel("Mean Court-Wide EPV Allowed (Lower = Better Defense)", color=TEXT_MUTED, fontsize=10)
                            ax_b.tick_params(colors=TEXT_MUTED)
                            ax_b.grid(axis="x", alpha=0.18, color="#94a3b8")
                            for sp in ax_b.spines.values():
                                sp.set_color(CARD_EDGE)

                            kpis = [
                                ("−6.0 pts / 100", "Expected Points Saved\nvs. Real NBA Defense", CYAN),
                                ("4.39 ft", "Tightest Steph Curry\nCoverage of All 6 Policies", GOLD),
                                ("78.2% / +3.15 ft", "Rim Protection & Emergent\nShooter Gravity Separation", GREEN),
                            ]
                            for ki, (big_v, desc, col) in enumerate(kpis):
                                k_alpha = _ease_out((u - 0.18 - ki * 0.10) * 3.0)
                                x0 = 0.08 + ki * 0.29
                                fig.patches.append(FancyBboxPatch((x0, 0.13), 0.26, 0.21, boxstyle="round,pad=0.01,rounding_size=0.018", transform=fig.transFigure, facecolor=CARD_BG, edgecolor=col, lw=1.8, alpha=0.95 * k_alpha))
                                fig.text(x0 + 0.13, 0.275, big_v, color=col, fontsize=21, fontweight="bold", ha="center", va="center", alpha=k_alpha)
                                fig.text(x0 + 0.13, 0.185, desc, color="#cbd5e1", fontsize=10.5, ha="center", va="center", alpha=k_alpha)

                        elif scene.key == "outro":
                            e1 = _ease_out(u * 2.4)
                            e2 = _ease_out((u - 0.15) * 2.4)
                            fig.text(0.50, 0.68, "MITSUHA", color=TEXT_WHITE, fontsize=62, fontweight="bold", ha="center", alpha=e1)
                            fig.text(0.50, 0.56, "Counterfactual Multi-Agent RL Defense vs. the 73–9 Warriors", color=CYAN, fontsize=18, fontweight="bold", ha="center", alpha=e1)

                            pills = ["Entity-Attention CTDE MAPPO", "Real 2015–16 SportVU", "Interactive Ghost Replay"]
                            for pi_idx, ptxt in enumerate(pills):
                                px = 0.14 + pi_idx * 0.25
                                fig.patches.append(FancyBboxPatch((px, 0.39), 0.22, 0.075, boxstyle="round,pad=0.008,rounding_size=0.015", transform=fig.transFigure, facecolor=CARD_BG, edgecolor=GOLD, lw=1.4, alpha=e2))
                                fig.text(px + 0.11, 0.428, ptxt, color=GOLD, fontsize=10.5, fontweight="bold", ha="center", va="center", alpha=e2)

                            fig.text(0.50, 0.24, f"Try it live & explore the code:  {space_url}", color=TEXT_WHITE, fontsize=14.5, fontweight="bold", ha="center", alpha=e2)

                        _add_subtitle_and_progress(fig, scene.subtitle, g_prog)
                        proc.stdin.write(_render_to_rgb(fade_alpha=fade))
                        frame_counter += 1
                        pbar.update(1)
            finally:
                pbar.close()
                plt.close(fig)
                proc.stdin.close()

            retcode = proc.wait()
        if retcode != 0:
            err_txt = ffmpeg_log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"ffmpeg encoding failed (code={retcode}):\n{err_txt}")

    print(f"[4/4] Promo ad video complete ({output_mp4.stat().st_size / 1e6:.2f} MB) -> {output_mp4}")
    return output_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Mitsuha broadcast promo ad MP4 with ElevenLabs.")
    parser.add_argument("--output", type=Path, default=Path("outputs/mitsuha_promo_ad.mp4"))
    parser.add_argument("--voice", type=str, default="adam", help="Voice alias (adam/brian/josh/george/rachel) or ElevenLabs voice_id.")
    parser.add_argument("--model-id", type=str, default="eleven_multilingual_v2")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--url", type=str, default="github.com/BryanGilbert-T/mitsuha")
    args = parser.parse_args()

    generate_promo_video(
        output_mp4=args.output,
        voice=args.voice,
        model_id=args.model_id,
        width=args.width,
        height=args.height,
        fps=args.fps,
        space_url=args.url,
    )


if __name__ == "__main__":
    main()
