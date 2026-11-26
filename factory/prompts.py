"""Turns a script shot into full image/video prompts with the character descriptions."""


def image_prompt(shot: dict, cfg: dict) -> str:
    ch = cfg["character"]
    cast = [ch["cast"][c] for c in shot.get("characters", []) if c in ch["cast"]]
    return ", ".join([ch["style"], *cast, shot["image_prompt"]])


def negative_prompt(cfg: dict) -> str:
    return cfg["character"]["negative"]


def video_prompt(shot: dict) -> str:
    return f"{shot['motion_prompt']}. {shot['image_prompt']}. smooth natural motion, 3d animation"


def seed(ep_id, shot_id) -> int:
    return int(ep_id) * 1000 + int(shot_id)
