"""Week 4 verification tests: curated demo bundle, Plotly interactive court, Gradio app & GIF check."""

from __future__ import annotations

import json
import py_compile
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.parse_sportvu import load_possessions_npz

ASSETS_DIR = ROOT / "demo_assets"


def test_demo_assets_bundle_integrity() -> None:
    """Verify all bundled Week 4 demo assets exist and curated unseen plays load cleanly."""
    required = [
        "mappo_attn_gravity_best.pt",
        "mappo_attn_nogravity_best.pt",
        "warriors_gravity_2015_16.parquet",
        "curated_unseen_plays.npz",
        "curated_unseen_plays.meta.json",
        "week3_unseen_test_report.csv",
        "mappo_learning_curves.png",
        "week3_tactics_comparison.png",
    ]
    for fname in required:
        fp = ASSETS_DIR / fname
        assert fp.exists() and fp.stat().st_size > 0, f"Missing demo asset: {fp}"

    plays = load_possessions_npz(ASSETS_DIR / "curated_unseen_plays.npz")
    assert len(plays) == 30
    assert plays[0].possession_id == "0021500314_245"
    assert len(set(p.game_id for p in plays)) == 3


def test_syntax_and_week4_notebook_json() -> None:
    """Always verify app.py, interactive_court.py compile cleanly and notebook 04 JSON is valid."""
    py_compile.compile(str(ROOT / "src" / "interactive_court.py"), doraise=True)
    py_compile.compile(str(ROOT / "app.py"), doraise=True)
    nb = json.loads((ROOT / "notebooks" / "04_week4_launch_demo.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) >= 6


def test_interactive_plotly_and_gradio_smoke() -> None:
    """Run full interactive Plotly + Gradio + fixed-canvas GIF smoke tests when deps are installed."""
    try:
        import plotly  # noqa: F401
        import gradio  # noqa: F401
    except ImportError:
        print("[skip] plotly/gradio not installed in local env; full UI smoke test runs in Colab/HF Space.")
        return

    import app as mitsuha_app

    assert len(mitsuha_app.PLAY_CHOICES) == 30
    assert len(mitsuha_app.POLICY_CHOICES) >= 3

    # 1. Test Tab 1 simulation (Plotly Ghost Replay + Live EPV + Scorecard)
    court_fig, epv_fig, scorecard = mitsuha_app.simulate_possession(
        play_label=mitsuha_app.PLAY_CHOICES[0],
        policy_name=mitsuha_app.POLICY_CHOICES[0],
        show_real_def=True,
        show_threat_rings=True,
        reactive_offense=True,
    )
    assert len(court_fig.frames) >= 20
    assert len(epv_fig.data) >= 2
    assert "Mean Court-Wide EPV" in scorecard

    # 2. Test Tab 2 Gravity Explorer
    grav_fig, grav_md = mitsuha_app.render_gravity_explorer("Stephen Curry (#30)", 6.5)
    assert len(grav_fig.data) == 1
    assert "Deep Logo 3-Pointer" in grav_md

    # 3. Test fixed-canvas GIF export (all frames identical dimensions)
    from PIL import Image

    gif_path = Path(
        mitsuha_app.export_play_gif(
            play_label=mitsuha_app.PLAY_CHOICES[0],
            policy_name=mitsuha_app.POLICY_CHOICES[0],
            show_threat_rings=True,
            reactive_offense=True,
        )
    )
    assert gif_path.exists() and gif_path.stat().st_size > 20_000
    with Image.open(gif_path) as im:
        base_size = im.size
        assert im.n_frames >= 20
        for fi in range(im.n_frames):
            im.seek(fi)
            assert im.size == base_size

    # 4. Test Gradio Blocks construction
    demo = mitsuha_app.build_demo()
    assert demo is not None


if __name__ == "__main__":
    test_demo_assets_bundle_integrity()
    test_syntax_and_week4_notebook_json()
    test_interactive_plotly_and_gradio_smoke()
    print("ALL WEEK 4 TESTS PASSED!")
