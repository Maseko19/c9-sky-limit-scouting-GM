import os
import pandas as pd
import numpy as np

print("CWD before:", os.getcwd())
df = pd.read_csv(r"C:\Users\Gift\Desktop\VS_CODE\c9-sky-limit-scouting-GM\data\c9_kills_checkpoint.csv")
print("Loaded shape:", df.shape)
print(df.head(10))

# %%
df.info()
print(df.isnull().sum())

# %%
df['occurred_at'] = pd.to_datetime(df['occurred_at'], format="ISO8601", utc=True, errors="coerce" )
df['occurred_at'].info()
# %%
print(df[["series_id", "game_id", "round_seq", "occurred_at", "sequence_number"]].head(5))

# %%
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 0)
pd.set_option("display.max_colwidth", None)

# %%
df = df.sort_values(
    by = ["series_id", "game_id", "round_seq", "occurred_at", "sequence_number"],
    ascending = True,
    na_position = "last",
).reset_index(drop = True)

print(df[["series_id", "game_id", "round_seq", "occurred_at", "sequence_number"]].head(5).to_string())
print("Index starts at 0 and ends at len-1:", df.index.tolist()[:3], df.index.tolist()[-3:])

# %%
df["killer_name"] = df["killer_name"].str.strip()
df["victim_name"] = df["victim_name"].str.strip()


df["killer_side"] = df["killer_side"].str.strip().str.lower()
df["victim_side"] = df["victim_side"].str.strip().str.lower()

print(df["killer_side"].value_counts(dropna = False))
print(df["victim_side"].value_counts(dropna = False))


# %%
print(df['killer_team_id'].unique())
print(df['killer_name'].unique())

# %%
check = df[df['killer_team_id'] == df['victim_team_id']]
print(check.head())

# %%
print('####################################################################################################################################')

# %%
df[df["killer_name"].isin(["OXY", "Xeppaa", "v1c"])][["killer_name", "killer_team_id"]].drop_duplicates()


# %%

df[df["killer_team_id"].isin([79, 1079])][["killer_team_id", "killer_name"]].drop_duplicates()



# %%
C9_TEAM_ID = 79
df["is_c9_killer"] = df["killer_team_id"] == C9_TEAM_ID
df["is_c9_victim"] = df["victim_team_id"] == C9_TEAM_ID
print(df["first_kill"].value_counts(dropna=False))
fk_per_round = df[df["first_kill"]].groupby(["series_id", "game_id", "round_seq"]).size()
print(fk_per_round.value_counts())


# %%
df["c9_first_kill"] = df["is_c9_killer"] & df["first_kill"]
df["c9_first_death"] = df["is_c9_victim"] & df["first_kill"]

print("C9 First Kills:", int(df["c9_first_kill"].sum()))
print("C9 First Deaths:", int(df["c9_first_death"].sum()))
print("Total == first_kill sum:", (df["c9_first_kill"].sum() + df["c9_first_death"].sum()) == df["first_kill"].sum())


# %%
other_fk = df[df["first_kill"] & ~df["c9_first_kill"] & ~df["c9_first_death"]]
print("Count of non-79 opening kills:", len(other_fk))
print(other_fk[["killer_team_id", "killer_name", "victim_team_id", "victim_name"]].value_counts().head(10))


# %%
TRADE_WINDOW_SEC: float = 5.0
ROUND_KEYS: list[str] = ["series_id", "game_id", "round_seq"]


def detect_round_trades(
    round_df: pd.DataFrame,
    window_sec: float = TRADE_WINDOW_SEC,
) -> pd.DataFrame:
    """Detect revenge trades within a single chronologically ordered round."""
    n_rows = len(round_df)
    traded_flags = [False] * n_rows
    trade_times = [np.nan] * n_rows

    if n_rows <= 1:
        return pd.DataFrame(
            {"is_traded": traded_flags, "time_to_trade_sec": trade_times},
            index=round_df.index,
        )

    times = round_df["occurred_at"].tolist()
    killers = round_df["killer_id"].tolist()
    victims = round_df["victim_id"].tolist()
    victim_teams = round_df["victim_team_id"].tolist()
    killer_teams = round_df["killer_team_id"].tolist()

    for i in range(n_rows):
        t_i = times[i]
        if pd.isna(t_i):
            continue

        killer_i = killers[i]
        victim_team_i = victim_teams[i]

        for j in range(i + 1, n_rows):
            t_j = times[j]
            if pd.isna(t_j):
                continue

            delta_sec = (t_j - t_i).total_seconds()
            if delta_sec < 0.0:
                continue
            if delta_sec > window_sec:
                break

            if killer_teams[j] == victim_team_i and victims[j] == killer_i:
                traded_flags[i] = True
                trade_times[i] = delta_sec
                break

    return pd.DataFrame(
        {"is_traded": traded_flags, "time_to_trade_sec": trade_times},
        index=round_df.index,
    )


def add_trade_features(
    df: pd.DataFrame,
    window_sec: float = TRADE_WINDOW_SEC,
) -> pd.DataFrame:
    """Add `is_traded`, `time_to_trade_sec`, and Cloud9 trade flags to `df`."""
    out = df.copy()
    out["occurred_at"] = pd.to_datetime(
        out["occurred_at"], format="ISO8601", utc=True, errors="coerce"
    )
    out = out.sort_values(
        by=[*ROUND_KEYS, "occurred_at", "sequence_number"],
        ascending=True,
        na_position="last",
    ).reset_index(drop=True)

    trade_parts: list[pd.DataFrame] = []
    for _, round_slice in out.groupby(ROUND_KEYS, sort=False):
        trade_parts.append(detect_round_trades(round_slice, window_sec=window_sec))

    trades_df = pd.concat(trade_parts, axis=0).reindex(out.index)
    out["is_traded"] = trades_df["is_traded"].astype(bool)
    out["time_to_trade_sec"] = trades_df["time_to_trade_sec"].astype(float)

    if "is_c9_victim" in out.columns:
        out["c9_victim_traded"] = out["is_c9_victim"] & out["is_traded"]
    if "is_c9_killer" in out.columns:
        out["c9_killer_was_traded"] = out["is_c9_killer"] & out["is_traded"]

    return out


# Run in your console / script:
df = add_trade_features(df, window_sec=5.0)
print(df["is_traded"].value_counts(dropna=False))
print(df.loc[df["is_traded"], ["series_id", "round_seq", "killer_name", "victim_name", "is_traded", "time_to_trade_sec"]].head(10).to_string())


# %%
df['weapon'].value_counts(dropna = False)


# %%

PRIMARY_RIFLES = {"phantom", "vandal", "bulldog", "guardian"}
SNIPERS = {"operator", "outlaw", "marshal"}
SMG_SHOTGUN_HEAVY = {"stinger", "spectre", "bucky", "judge", "odin", "ares"}
SIDEARMS = {"classic", "shorty", "frenzy", "ghost", "sheriff", "bandit"}


def add_side_and_weapon_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add weapon normalization, weapon tiers, gun-kill flag, and Cloud9 side context."""
    out = df.copy()

    weapon_series = out["weapon"].astype("string").str.strip().str.lower()
    out["weapon_clean"] = weapon_series.fillna("ability_or_other")

    out["is_gun_kill"] = (
        weapon_series.notna() & (weapon_series != "melee")
    ).fillna(False).astype(bool)

    conditions = [
        weapon_series.isin(PRIMARY_RIFLES).fillna(False).to_numpy(dtype=bool),
        weapon_series.isin(SNIPERS).fillna(False).to_numpy(dtype=bool),
        weapon_series.isin(SMG_SHOTGUN_HEAVY).fillna(False).to_numpy(dtype=bool),
        weapon_series.isin(SIDEARMS).fillna(False).to_numpy(dtype=bool),
        (weapon_series == "melee").fillna(False).to_numpy(dtype=bool),
    ]
    choices = [
        "primary_rifle",
        "sniper",
        "smg_shotgun_heavy",
        "sidearm",
        "melee",
    ]
    out["weapon_tier"] = np.select(conditions, choices, default="non_gun")

    if "is_c9_killer" in out.columns and "is_c9_victim" in out.columns:
        out["c9_side"] = np.select(
            [
                out["is_c9_killer"].fillna(False).to_numpy(dtype=bool),
                out["is_c9_victim"].fillna(False).to_numpy(dtype=bool),
            ],
            [out["killer_side"], out["victim_side"]],
            default=None,
        )
        out["c9_attack_kill"] = (
            out["is_c9_killer"] & (out["killer_side"] == "attacker")
        ).fillna(False).astype(bool)
        out["c9_defense_kill"] = (
            out["is_c9_killer"] & (out["killer_side"] == "defender")
        ).fillna(False).astype(bool)

    return out




# %%
df = add_side_and_weapon_features(df)
print(df["weapon_tier"].value_counts(dropna=False))
print(df["is_gun_kill"].value_counts(dropna=False))
print(df["c9_side"].value_counts(dropna=False))



# %%

df[["killer_x", "killer_y", "victim_x", "victim_y"]].describe()
# %%


def add_spatial_features(
    df: pd.DataFrame,
    coord_bound: float = 25000.0,
) -> pd.DataFrame:
    """Add displacement, Euclidean engagement distance, and coordinate-outlier flags."""
    out = df.copy()

    kx = out["killer_x"].astype(float)
    ky = out["killer_y"].astype(float)
    vx = out["victim_x"].astype(float)
    vy = out["victim_y"].astype(float)

    out["kill_dx"] = vx - kx
    out["kill_dy"] = vy - ky
    out["engagement_distance"] = np.hypot(out["kill_dx"], out["kill_dy"])

    out["is_extreme_coord"] = (
        (kx.abs() > coord_bound)
        | (ky.abs() > coord_bound)
        | (vx.abs() > coord_bound)
        | (vy.abs() > coord_bound)
    ).fillna(False).astype(bool)

    return out


df = add_spatial_features(df)
print(df["engagement_distance"].describe())
print("Extreme coordinate rows:", int(df["is_extreme_coord"].sum()))


# %%

def add_engagement_range_buckets(
    df: pd.DataFrame,
    close_cutoff: float = 1050.0,
    long_cutoff: float = 2250.0,
) -> pd.DataFrame:
    """Bucket `engagement_distance` into tactical ranges while isolating extreme coordinates."""
    out = df.copy()
    dist = out["engagement_distance"].astype(float)
    extreme = out["is_extreme_coord"].fillna(False).to_numpy(dtype=bool)

    conditions = [
        extreme,
        (dist < close_cutoff).fillna(False).to_numpy(dtype=bool),
        ((dist >= close_cutoff) & (dist <= long_cutoff)).fillna(False).to_numpy(dtype=bool),
        (dist > long_cutoff).fillna(False).to_numpy(dtype=bool),
    ]
    choices = ["outlier_coord", "close", "medium", "long"]
    out["engagement_range"] = np.select(conditions, choices, default="unknown")
    return out


df = add_engagement_range_buckets(df)
print(df["engagement_range"].value_counts(dropna=False))

# %%

print("Final shape:", df.shape)
print("Total null cells across non-optional columns:", df.drop(columns=["weapon", "time_to_trade_sec", "c9_side"]).isna().sum().sum())

df.to_parquet("data/c9_kills_features.parquet", index=False)
df.to_csv("data/c9_kills_features.csv", index=False)
print("Saved processed feature dataset successfully.")

