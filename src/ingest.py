from pathlib import Path
from typing import Iterator
import io
import json
import pandas as pd
import zstandard as zstd

try:
    _BASE_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = _BASE_DIR.parent
    DATA_ROOT = PROJECT_ROOT.parent / "stl-hackathon-2026-grid-starter"
except NameError:
    _CWD = Path.cwd().resolve()
    PROJECT_ROOT = _CWD.parent if _CWD.name == "src" else _CWD
    DATA_ROOT = PROJECT_ROOT.parent / "stl-hackathon-2026-grid-starter"

DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "data" / "c9_kills_checkpoint.csv"


def load_series_index(
    data_root: Path = DATA_ROOT,
    team_filter: str | None = "Cloud9",
) -> pd.DataFrame:
    """Load val/series.csv, optionally filter by team name, and resolve event file paths."""
    series_path = data_root / "val" / "series.csv"
    if not series_path.exists():
        raise FileNotFoundError(f"Series index not found: {series_path.resolve()}")

    df = pd.read_csv(series_path)

    if team_filter and "teams" in df.columns:
        mask = df["teams"].astype(str).str.contains(team_filter, case=False, na=False)
        df = df[mask].copy()

    df["event_file_path"] = df["file"].apply(
        lambda rel_path: str((data_root / str(rel_path)).resolve()) if pd.notna(rel_path) else None
    )
    df["has_ability_supplement"] = (
        df["ability_supplement"].notna() if "ability_supplement" in df.columns else False
    )

    return df.reset_index(drop=True)


def iter_match_events(event_path: str | Path) -> Iterator[dict]:
    """Stream a Zstandard-compressed JSONL match file line-by-line without decompressing to disk."""
    path = Path(event_path)
    if not path.exists():
        raise FileNotFoundError(f"Event stream file not found: {path.resolve()}")

    decompressor = zstd.ZstdDecompressor()

    with open(path, "rb") as raw_file:
        with decompressor.stream_reader(raw_file) as zstd_stream:
            with io.TextIOWrapper(zstd_stream, encoding="utf-8") as text_stream:
                for line_num, raw_line in enumerate(text_stream, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid JSON on line {line_num} of {path.name}: {exc}"
                        ) from exc

                    if isinstance(record, dict):
                        yield record


def _extract_primary_weapon(player_delta_round: dict) -> str | None:
    """Safely extract the first weapon key from round.weaponKills if present."""
    weapon_kills = player_delta_round.get("weaponKills")
    if isinstance(weapon_kills, dict) and weapon_kills:
        return next(iter(weapon_kills.keys()))
    return None


def _extract_game_and_round_context(
    series_state_delta: dict,
) -> tuple[str | None, str | None, int | None]:
    """Extract game_id, round_id, and round sequence number from seriesStateDelta.games."""
    games = series_state_delta.get("games")
    if not isinstance(games, list) or not games:
        return None, None, None

    first_game = games[0] if isinstance(games[0], dict) else {}
    game_id = first_game.get("id")

    segments = first_game.get("segments")
    if not isinstance(segments, list) or not segments:
        return game_id, None, None

    first_seg = segments[0] if isinstance(segments[0], dict) else {}
    round_id = first_seg.get("id")
    round_seq = first_seg.get("sequenceNumber")
    return game_id, round_id, round_seq


def extract_kills_df(
    event_path: str | Path,
    series_id: int | str | None = None,
) -> pd.DataFrame:
    """Parse all player-killed-player events from a match event stream into a flat DataFrame."""
    rows: list[dict] = []

    for record in iter_match_events(event_path):
        rec_series_id = record.get("seriesId", series_id)
        occurred_at = record.get("occurredAt")
        seq_num = record.get("sequenceNumber")

        for ev in record.get("events", []):
            if not isinstance(ev, dict) or ev.get("type") != "player-killed-player":
                continue

            actor = ev.get("actor") or {}
            target = ev.get("target") or {}
            delta = ev.get("seriesStateDelta") or {}

            actor_state = actor.get("state") or {}
            actor_game = actor_state.get("game") or {}
            actor_pos = actor_game.get("position") or {}
            actor_delta_round = ((actor.get("stateDelta") or {}).get("round")) or {}

            target_state = target.get("state") or {}
            target_game = target_state.get("game") or {}
            target_pos = target_game.get("position") or {}

            game_id, round_id, round_seq = _extract_game_and_round_context(delta)

            rows.append(
                {
                    "series_id": rec_series_id,
                    "occurred_at": occurred_at,
                    "sequence_number": seq_num,
                    "game_id": game_id,
                    "round_id": round_id,
                    "round_seq": round_seq,
                    "killer_id": actor.get("id"),
                    "killer_name": actor_state.get("name"),
                    "killer_team_id": actor_state.get("teamId"),
                    "killer_side": actor_state.get("side"),
                    "killer_x": actor_pos.get("x"),
                    "killer_y": actor_pos.get("y"),
                    "victim_id": target.get("id"),
                    "victim_name": target_state.get("name"),
                    "victim_team_id": target_state.get("teamId"),
                    "victim_side": target_state.get("side"),
                    "victim_x": target_pos.get("x"),
                    "victim_y": target_pos.get("y"),
                    "weapon": _extract_primary_weapon(actor_delta_round),
                    "first_kill": bool(actor_delta_round.get("firstKill", False)),
                }
            )

    return pd.DataFrame(rows)


def extract_kills_checkpoint_csv(
    series_df: pd.DataFrame,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    batch_size: int = 5,
) -> Path:
    """Stream kills per series in bounded batches and save/append to a checkpoint CSV."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    out_path = Path(checkpoint_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    completed_series: set[str] = set()
    if out_path.exists():
        existing = pd.read_csv(out_path, usecols=["series_id"])
        completed_series = set(existing["series_id"].astype(str).unique())

    pending_dfs: list[pd.DataFrame] = []
    series_in_batch = 0
    write_header = not out_path.exists()

    for idx, row in series_df.iterrows():
        s_id = str(row["series_id"])
        if s_id in completed_series:
            print(f"[{idx + 1}/{len(series_df)}] Skipping series_id={s_id} (already checkpointed)")
            continue

        event_file = row.get("event_file_path")
        if not event_file or not Path(event_file).exists():
            print(f"[{idx + 1}/{len(series_df)}] Warning: missing event file for series_id={s_id}")
            continue

        match_df = extract_kills_df(event_path=event_file, series_id=row["series_id"])
        print(
            f"[{idx + 1}/{len(series_df)}] Extracted {len(match_df)} kills for series_id={s_id}"
        )
        if not match_df.empty:
            pending_dfs.append(match_df)

        series_in_batch += 1

        if series_in_batch >= batch_size:
            if pending_dfs:
                batch_df = pd.concat(pending_dfs, ignore_index=True)
                batch_df.to_csv(out_path, mode="a", index=False, header=write_header)
                write_header = False
                pending_dfs.clear()
                print(f"Saved batch to {out_path}")
            series_in_batch = 0

    if pending_dfs:
        batch_df = pd.concat(pending_dfs, ignore_index=True)
        batch_df.to_csv(out_path, mode="a", index=False, header=write_header)
        print(f"Saved final remaining batch to {out_path}")

    return out_path


if __name__ == "__main__":
    c9_series_df = load_series_index(team_filter="Cloud9")
    print(f"Cloud9 series count: {len(c9_series_df)}")

    checkpoint_file = extract_kills_checkpoint_csv(
        series_df=c9_series_df,
        checkpoint_path=DEFAULT_CHECKPOINT_PATH,
        batch_size=5,
    )

    if checkpoint_file.exists():
        checkpoint_df = pd.read_csv(checkpoint_file)
        print(f"Checkpoint loaded: {checkpoint_file} | shape={checkpoint_df.shape}")
        print(checkpoint_df.head(6))

print(checkpoint_df["series_id"].nunique())
