# Leo Episode Factory

Free, fully-cloud pipeline that turns a line in `data/episodes.csv` into a finished
YouTube Short / Instagram Reel, every day, with your laptop switched off.

```
GitHub Actions (every 2 h) ──► Gemini/Groq writes the script
                           ──► Kaggle free GPU: SDXL (+Leo LoRA) keyframes, Wan 2.2 video clips
                           ──► Kokoro voice, FFmpeg edit, captions, thumbnails
                           ──► Google Drive  LeoFactory/1_review/
You (phone, Drive app)     ──► move folder to 2_approved/  (or 3_rejected/ + note.txt)
GitHub Actions             ──► uploads to YouTube + Instagram, moves to 4_published/
```

Backups are built in. If Kaggle is out of hours, images come from Cloudflare and shots use
zoom/pan motion. If Gemini fails, Groq writes the script. An episode always gets made.

---

## One-time setup (≈1–2 hours)

### 1. GitHub (the brain)
1. Create a free account → **New repository** → name `leo-factory` → **Private**.
2. Upload this whole folder to it (GitHub Desktop, or `git push`).
3. Repo → **Settings → Secrets and variables → Actions → New repository secret** for each
   secret below.

### 2. Script writer: Gemini (free)
- https://aistudio.google.com → **Get API key** → secret `GEMINI_API_KEY`.
- Backup (optional): https://console.groq.com → API Keys → secret `GROQ_API_KEY`.

### 3. Free GPU: Kaggle
1. https://www.kaggle.com → sign up → **Settings → Phone verification** (unlocks GPU + internet).
2. **Settings → API Tokens → Generate New Token** → copy the token (shown once) → secret
   `KAGGLE_API_TOKEN`.
3. Your username (from your profile URL, `kaggle.com/<username>`) → secret `KAGGLE_USERNAME`.
   (Older accounts with a `kaggle.json` file can use `KAGGLE_KEY` instead of the token.)

### 4. Backup images: Cloudflare (free, no card)
1. https://dash.cloudflare.com → sign up. The Account ID is in the URL / right sidebar → `CF_ACCOUNT_ID`.
2. **My Profile → API Tokens → Create Token → "Workers AI"** template → `CF_API_TOKEN`.

### 5. Google Drive storage (your 2 TB)
On any computer, once:
1. Install rclone: `winget install Rclone.Rclone`
2. `rclone config` → `n` (new) → name **gdrive** → storage **drive** → leave client id/secret
   empty → scope **1 (full access)** → defaults → **auto config: y** → log in with the Drive
   account → finish.
3. `rclone config file` shows where `rclone.conf` is. Open it, copy **everything** →
   secret `RCLONE_CONFIG`.
4. Folders `LeoFactory/0_assets/music, 1_review, 2_approved, 3_rejected, 4_published`
   are created automatically on the first run.
5. Put background music (YouTube Audio Library / Pixabay, free for commercial use) in
   `LeoFactory/0_assets/music/`. Put a mood in the file name (`funny_ukulele.mp3`,
   `heartwarming_piano.mp3`) and the factory matches it to the episode's mood.

### 6. YouTube upload
1. https://console.cloud.google.com → new project `leo-factory`.
2. **APIs & Services → Library → YouTube Data API v3 → Enable**.
3. **OAuth consent screen** → External → fill the app name and your email → add yourself as a
   test user → then click **Publish app** (status "In production").
   ⚠️ If it stays in *Testing*, the login expires every 7 days.
4. **Credentials → Create credentials → OAuth client ID → Desktop app** → copy the ID and secret
   → secrets `YT_CLIENT_ID`, `YT_CLIENT_SECRET`.
5. Run once: `python tools/get_youtube_token.py <client_id> <client_secret>` → log in with
   the channel's account → copy the printed token → secret `YT_REFRESH_TOKEN`.
6. **Audit:** new API projects can only upload **private** videos. Until Google approves the
   free audit (https://support.google.com/youtube/contact/yt_api_form), publish each video
   with one tap in the YouTube Studio app. After approval, set `youtube.privacy: scheduled`
   in `config.yaml`.

### 7. Instagram (optional, later)
Needs an Instagram **Creator/Business** account linked to a Facebook Page, plus a Meta
developer app with `instagram_content_publish`. Secrets `IG_USER_ID`, `IG_ACCESS_TOKEN`
(use a **Page** token from a long-lived user token so it doesn't expire). Then set
`instagram.enabled: true`. Until then, post the Drive video with Meta Business Suite.

### 8. Test, then go live
1. GitHub repo → **Actions → Leo Factory → Run workflow → tick "Test run"**. This makes
   episode 1 with placeholders. Download `mock-episode` from the run page to check it.
2. **Run workflow** again without the tick, which runs the real thing. After that it runs every
   2 hours by itself.

---

## Daily use (phone only)
- **Google Drive app → LeoFactory/1_review** → watch `final.mp4`.
- Good → move the folder to **2_approved**. It's posted within 2 hours.
- Bad → move it to **3_rejected**, optionally add `note.txt` ("make it funnier", "Mia
  should be in it"). It gets re-made with your note.
- Status board: `data/episodes.csv` on GitHub. Edit titles/loglines there any time, add new
  episodes at the bottom, or set an `error` episode back to `todo` to retry it.

## Consistent character: train the Leo LoRA (once)
1. Make 20–30 consistent Leo images (Gemini image editing works well: "same robot, new pose").
2. Train an SDXL LoRA on a free Kaggle notebook (e.g. with kohya_ss / OneTrainer), trigger
   word `leo_robot`.
3. Upload `leo_robot.safetensors` as a **private Kaggle Dataset** named `leo-lora`.
4. In `config.yaml` set `gpu.lora_dataset: "<your-kaggle-username>/leo-lora"`.
   Every keyframe now uses the LoRA.

## Free limits (approximate, can change)
| Service | Free limit | This factory uses |
|---|---|---|
| GitHub Actions (private repo) | 2,000 min/month | ≈ 600–900 |
| Kaggle GPU | 30 h/week | ≈ 30–60 min per episode |
| Gemini API | generous daily limit | 1–3 calls per episode |
| Cloudflare Workers AI | daily free allowance | backup only |
| YouTube API | ≈ 6 uploads/day | ≤ 2 |

## Commands (local testing)
```
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m factory make --episode 1 --mock   # offline test → work/drive/1_review
.venv\Scripts\python -m factory status
.venv\Scripts\python -m factory check
```

## Files
| Path | What |
|---|---|
| `config.yaml` | all settings (no secrets) |
| `data/episodes.csv` | the 100 episodes + live status |
| `data/character_bible.md` | the story rules the script writer follows |
| `data/scripts/` | generated scripts (saved by the bot) |
| `factory/` | the pipeline code |
| `factory/gpu_job_template.py` | what runs on the Kaggle GPU |
| `workflows/` | ComfyUI workflows (SDXL, SDXL+LoRA, Wan 2.2) |
| `.github/workflows/factory.yml` | the schedule |
