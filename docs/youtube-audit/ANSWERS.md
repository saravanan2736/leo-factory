# YouTube API Audit: answers to copy into the form

Form: https://support.google.com/youtube/contact/yt_api_form
Sign in with the **Scarf and Bolts Google account** before filling it in.

Fields marked **[YOU]** need your own details. Never put passwords anywhere in this form.

---

## Section 1: Request Type
- **Select the reason:** Complete a compliance audit to request for additional quota
  *(this is the first audit; it is what removes the "private only" lock on uploads, even though we keep the default quota)*

## Section 2: Organization and Contact Information
- **Are you applying:** As an individual user
- **Your Full Legal Name:** [YOU], exactly as on your ID
- **Organization's Legal Name** (if still shown): Scarf and Bolts
- **Primary Website:** `https://saravanan2736.github.io/scarfandbolts/`
- **Country / Street / City / State / Postal Code:** [YOU]
- **Category:** the closest to *Media & Entertainment*
- **Organization Size / Type:** Independent Developer/Sole Proprietor
- **Primary Contact Name / Email:** [YOU], use the email of the channel's Google account
- **Primary Technical Contact:** tick *Same as Primary Contact*

## Section 3: Business Model and Google Contacts
**Describe your organization's work as it relates to YouTube:**
> Scarf and Bolts is an independent YouTube channel (youtube.com/@ScarfandBolts) that publishes short, family-friendly animated stories about a small robot named Leo. I am the sole owner and operator. I use a private internal tool, "Leo Factory", to upload my own original, human-approved videos to my own channel. The tool uses only videos.insert (upload) and channels.list (to confirm the connected channel at sign-in). It is not offered to anyone else and does not access any data about viewers or other channels. Every video is reviewed and approved by me before upload and is marked as altered/synthetic content.

- **Target audience:** Internal Users
- **How does your API Client monetize:** Free service (we do not charge users)
- **Ads on/within YouTube content:** Not applicable
- **Prior written approval:** *(leave empty)*
- **Google/YouTube Partner Manager:** No, I do not have a Google representative
- **How did you first learn about the YouTube Data API:** YouTube Data API documentation (developers.google.com/youtube)
- **Content Owner ID / Google Ads Customer ID:** *(leave empty)*

## Section 4: API Client Overview and Access Information
- **API Client Name:** Leo Factory
- **Contains "YouTube":** No, the name does not contain "YouTube"
- **Primary Access URL:** `https://saravanan2736.github.io/scarfandbolts/`
- **Privacy Policy URL:** `https://saravanan2736.github.io/scarfandbolts/privacy.html`
- **Terms of Service URL:** `https://saravanan2736.github.io/scarfandbolts/terms.html`
- **Is your API Client publicly accessible:** No
- **Demo account username / password:** *(leave EMPTY; do not share any password)*
- **Special Instructions for Access:**
> Leo Factory is a single-user internal tool with no public interface or login page. It runs as a scheduled job in my private GitHub repository and uploads only my own approved videos to my own channel. There is no demo account to share; the attached screenshots show the publishing workflow, the exact upload settings and the code that calls videos.insert, plus the OAuth consent screen.

## Section 5: Use Cases and Quota Extension Details
- **How many project numbers:** 1
- **Google Cloud Project Number:** [YOU] → Google Cloud Console, project **leo-factory**, dashboard "Welcome" card → *Project number* (digits only, not the project ID)
- **Use Case Category:** ✅ Video Uploading & Account Management, ✅ Internal Company Tool
- **Requires sign in with Google (OAuth 2.0):** Yes
- **Policies checkbox (derived metrics and data storage):** tick it
- **Expected API Usage Volume:** About 3,200 units per day: up to 2 uploads/day × 1,600 units (videos.insert), plus 1–2 channels.list calls.

**Evidence uploads (files are in `docs/youtube-audit/`):**
| Upload box | File |
|---|---|
| Privacy Policy Screenshots | `2_privacy_policy.png` |
| Homepage Screenshot | `1_homepage.png` |
| Terms of Service Documentation | `3_terms_of_service.png` |
| Conditional evidence (a) OAuth Flow | `5_oauth_consent.png`, `6_oauth_scopes.png`, `7_revoke_access.png` ← **[YOU] take these (see below)** |
| Conditional evidence (b) Upload Interface / (d) Feature | `4_upload_workflow.png` |

- **Endpoints:** ✅ `youtube.videos.insert` ✅ `youtube.channels.list`
- **Total quota:** No change / Default quota (10k quota points)
- **Detailed Justification:**
> We do not need more quota. The default 10,000 units covers our maximum of 2 uploads per day (≈3,200 units). We are completing this audit so videos uploaded through videos.insert from our (unaudited) project are no longer restricted to private. Every upload is our own original content, reviewed by a person before upload, sent only to our own channel (Scarf and Bolts), and marked with containsSyntheticMedia = true. We store only the OAuth refresh token (encrypted) and the IDs of our own uploaded videos.

## Sections 6–7: Additional Evidence / Attestations
- Section 6: nothing extra needed beyond the files above.
- Section 7: read each attestation, tick them, **Submit**.

---

## Screenshots you need to take (OAuth evidence)
Use **Win + Shift + S** to snip, then save into `docs/youtube-audit/`:
1. **`5_oauth_consent.png`**: Google Cloud → *Google Auth Platform → Branding* (shows the app name, homepage, privacy and terms links).
2. **`6_oauth_scopes.png`**: *Google Auth Platform → Data access* (shows the YouTube scopes).
   If the scope list is empty, click **Add or remove scopes**, add `.../auth/youtube.upload` and `.../auth/youtube.readonly`, then **Save**, and take the screenshot.
3. **`7_revoke_access.png`**: https://myaccount.google.com/connections → **Leo Factory** (shows the access it has and the *Delete all connections* / remove access button).

## Before you submit: one decision
**Made for kids?** YouTube legally requires you to mark videos *made for kids* if children are the main audience (US COPPA rules). Leo is a cute cartoon robot aimed at "the whole family", which YouTube may treat as kids' content. Kids' content gets no comments and no personalised ads (lower earnings), but marking it wrongly can lead to penalties. Decide this, then set `youtube.made_for_kids` in `config.yaml` (it's `false` now).

## After submitting
- Google usually replies by email in about 1–4 weeks, sometimes with follow-up questions.
- Once approved: change `youtube.privacy` in `config.yaml` from `private` to `scheduled` (or `public`).
