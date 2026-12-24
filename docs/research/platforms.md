# Short-form platform research (as of 2026-12-24)

Confidence: **A** = official page read directly (via WebFetch, which returns a model summary; spot-check exact wording) · **B** = official statement seen secondhand, several consistent sources, or one decent dataset · **C** = third-party/vendor blog · **H** = our own engineering heuristic (no source; calibrate on our data).
TikTok Help Center and Meta Business Help pages mostly did not render, so some items rest on B/C.

## 0. Design constraints that change the build
- TikTok ToS §3.4 bans scraping/crawling/automated extraction without written approval (A) [tos](https://www.tiktok.com/legal/page/us/terms-of-service/en). No TikTok crawler.
- YouTube API policy bans scraping, bans derived metrics from API data (audited developers have a separate path from 2026-06-01), and limits non-authorized statistics to 30 days (A) [policy](https://developers.google.com/youtube/terms/developer-policies). A "virality score" computed from API view counts is not allowed without that approval.
- All three platforms require AI disclosure for realistic content; all three restrict unoriginal/mass-produced content (section 3). Both must be quality checks.

## 1. Specs
### Video (A unless marked)
| | TikTok | YouTube Shorts | Instagram Reels |
|---|---|---|---|
| Container/codec | MP4/MOV/WebM; H.264 rec. | MP4 faststart, H.264 High, BT.709 | MP4/MOV, moov first, no edit lists; H.264/HEVC, 4:2:0, closed GOP |
| FPS | 23-60 | native (24-60) | 23-60 |
| Size/res | 360-4096 px per side | up to 1080x1920 (B) | max 1920 px wide; 9:16 rec. |
| Video bitrate | ads ≥516 kbps | 8 Mbps @24-30, 12 @48-60 | ≤25 Mbps VBR |
| Audio | (not specified) | AAC-LC 48 kHz, 384 kbps stereo | AAC ≤48 kHz, 128 kbps |
| Length | API max 10 min (standard accounts 3 min) | ≤3 min, square or vertical | API 3 s-15 min; app 20 min (C); >3 min not recommended to non-followers (C) |
| File | ≤4 GB | general YouTube limits | ≤300 MB |

Sources: [TikTok media reqs](https://developers.tiktok.com/doc/content-posting-api-media-requirements) · [YT encoding](https://support.google.com/youtube/answer/1722171) · [YT 3-min Shorts](https://support.google.com/youtube/answer/15424877) · [IG media API](https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/media)
- Shorts over 1 min with any active Content ID claim are blocked globally (A).

### Loudness (no official spec found for any platform)
- A third-party measurement of 135 videos (Oct 2026), seen only in a search snippet (page 404'd on fetch), reports medians IG -14.1, TikTok -21.2, Shorts -19.6 LUFS, i.e. only IG appears to normalize (C) [repo](https://github.com/shortformkit/short-form-video-delivery-2026).
- Recommendation: we normalize ourselves to -14 LUFS integrated, ≤-1 dBTP (industry convention, C/H).

### Safe zones on 1080x1920 (margins in px: top / bottom / left / right)
| Source | Margins | Conf |
|---|---|---|
| YouTube Shorts ads (Google): 10% top, 25% bottom, 10% right | 192 / 480 / 0 / 108 | A [link](https://business.google.com/us/ad-solutions/youtube-ads/shorts-ads/) |
| Meta Reels/Stories ads: 14% / 35% / 6% / 6% | 269 / 672 / 65 / 65 | B [Meta ads guide](https://www.facebook.com/business/ads-guide/update/image/instagram-reels) |
| TikTok, reading of official overlay at 4-line caption | 130 / 484 / 44 / 140 | C [link](https://www.sprites.ai/ad-specs/tiktok/safe-zone) |
| TikTok, most repeated third-party figure | 240 / 660 / 120 / 120 | C |

TikTok publishes overlay files, not numbers ([ads help](https://ads.tiktok.com/help/article/tiktok-auction-in-feed-ads), A).
Proposed universal boxes (H, built from the above):
- **strict** text box: x 120-940, y 270-1248 (warn if text leaves it)
- **hard** box: x 65-940, y 192-1436 (fail if essential text leaves it)

### Captions, titles, hashtags
| Platform | Limits | Conf |
|---|---|---|
| TikTok video | caption ≤2,200 UTF-16 units; `is_aigc` flag; `video_cover_timestamp_ms` picks cover | A [direct post](https://developers.tiktok.com/doc/content-posting-api-reference-direct-post) |
| TikTok photo | title ≤90, description ≤4,000; ≤35 images, JPEG/WebP, ≤1080p, ≤20 MB | A [photo post](https://developers.tiktok.com/doc/content-posting-api-reference-photo-post) |
| IG | caption ≤2,200, ≤20 @mentions, API field `is_ai_generated` (not for carousel children) | A |
| IG hashtags | **5 per post** since 2025-12-18 (developer doc still says 30) | B [SMT](https://www.socialmediatoday.com/news/instagram-implements-new-limits-on-hashtag-use/808309/) |
| YouTube hashtags | >60 → all ignored; up to 3 shown above title; must be relevant | A [link](https://support.google.com/youtube/answer/6390658) |
| YouTube title/description | ≤100 / ≤5,000 chars | B |
| TikTok hashtag count | no official cap found; use 3-5 | C |

Posting note: unaudited TikTok Content Posting API apps can only post to private accounts (A), which favors the drop-folder handoff.

### Covers
- IG Reels cover: JPEG, ≤8 MB, sRGB, 9:16; non-9:16 is center-cropped; feed share uses center 1:1 (A). Profile grid shows 3:4, so keep key content in the center 1080x1440 (B).
- IG feed/carousel images via API: JPEG, aspect 4:5 to 1.91:1, width 320-1440, ≤8 MB (A). So 9:16 or 3:4 slides need a 4:5 (1080x1350) variant for API posting.
- Shorts custom thumbnail: rolled out in stages in 2026; 1080x1920, <2 MB, shown cropped, keep text central; eligibility unclear (C) [link](https://ppc.land/youtube-lets-creators-add-shorts-thumbnails-from-their-phones/).

## 2. Retention evidence
### Official
- TikTok predicts finish, skip, favorite and time watched; finishing a longer video is a strong signal (A/B) [rec system](https://www.tiktok.com/safety/en/policies-and-engagement/recommendation-system), [newsroom](https://newsroom.tiktok.com/en-us/how-tiktok-recommends-videos-for-you).
- Instagram (Mosseri, Jan 2025): top signals are watch time, likes per reach, sends per reach (B). API exposes `reels_skip_rate` = skips in first 3 s (A) [insights](https://developers.facebook.com/docs/instagram-platform/reference/instagram-media/insights).
- YouTube: "Stayed to watch", "Engaged views" (excludes loops), "Average percentage viewed" (A) [help](https://support.google.com/youtubecreatorstudio/answer/12220281). Public Shorts views count every start and replay (A) [revisions](https://developers.google.com/youtube/v3/revision_history).
- Ads guidance: TikTok: proposition in first 3 s, prioritize first 6 s, use sound, CTA (A, ads) [link](https://ads.tiktok.com/help/article/creative-best-practices?lang=en). Google: hook in first seconds, <60 s preferred, sound-on design (A, ads).
- Meta: Reels ads with 9:16 + audio + safe zone had 34.5% lower cost per result than image ads (15 split tests, self-reported) (B) [link](https://www.facebook.com/business/ads/facebook-instagram-reels-ads).
### Studies / datasets (weak, observational)
- ~70% of sessions ended before 20% of duration (100 Shorts, 50 people) (B-small) [arXiv 2603.22663](https://arxiv.org/html/2603.22663).
- Length matters little for views: best vs worst band 24% apart, 4,604 TikToks (C) [faceless.so](https://faceless.so/research/faceless-shorts-benchmark).
- 15-30 s gets higher engagement; Reels 45-60 s sweet spot (69M videos, seen secondhand) (C).
### Folklore (no evidence found; treat as tunable heuristics)
- "Cut every 2-3 s": no study found linking cut rate to engagement.
- "Loops boost ranking": no official statement. "Best posting time": observational only. "Platforms target -14 LUFS": unsupported for TikTok/Shorts.
- Nobody publishes official benchmarks for retention or stayed-to-watch. Compare each post against the account's own percentiles.

## 3. AI disclosure and originality rules
| Platform | Disclosure | Unoriginal / monetization |
|---|---|---|
| TikTok | Label AI or heavily edited content showing realistic people/scenes; misleading/harmful content banned even if labeled (A; guidelines effective 2026-09-24) [link](https://www.tiktok.com/community-guidelines/en/integrity-authenticity) | "Unoriginal or reused material without anything new" is For You ineligible (A). Creator Rewards: ≥1 min, ≥1,000 qualified views (5 s+), original; excludes Duet, Stitch, Photo Mode, ads (A, EEA terms) [link](https://www.tiktok.com/legal/page/global/tiktok-creator-rewards-program-eea/en). AI not addressed there. |
| YouTube | Required for realistic synthetic people/events/scenes and focal AI music; not for animation, AI scripts, captions, own-voice clone (A) [link](https://support.google.com/youtube/answer/14328491) | Not monetizable: mass-produced/minimal variation, **image slideshows or scrolling text with little narrative**, generic AI templates, unrelated AI clips stitched, deceptive realism, AI personas as health/legal/finance/political experts, compilations, reading others' material (A) [link](https://support.google.com/youtube/answer/1311392). Creator-reported enforcement wave 2026-11-16..23 (C). |
| Instagram/Meta | Disclose photorealistic AI video/image or realistic AI audio; undisclosed = not recommended. Accounts regularly featuring an AI person need the "AI-generated profile" label (A; page updated 2026-12-02) [link](https://transparency.meta.com/enforcement/taking-action/transparency-for-ai-generated-media/) | Accounts mostly posting unoriginal reels/photos/carousels are not recommended (30-day rolling; since 2026-04-30). Borders, watermarks, subtitles, credit do not make content original (A) [link](https://creators.instagram.com/blog/rewarding-original-creators-on-instagram) |

## 4. Format templates (buildable recipes)
Timings and "why" are design hypotheses unless a source is named. "Stock" = licensed stock photos with pan/zoom. All: hook text by 0.5 s, burned captions if speech.

1. **Beat-synced montage** (12-25 s). 0-2 s best shot + title; cut on beats (0.5-2 s); drop at ~40% with payoff shot; last shot matches first. Src: AI clips/stock. Text: 3-7 word title, sparse labels. Audio: licensed track. Why: sound-on, fast novelty.
2. **Narrated AI story** (61-90 s). 0-3 s stakes line; 3-50 s beats every 3-6 s; twist 50-70 s; open question. Src: consistent-style AI images/clips. Text: word-synced captions. Audio: TTS + ducked bed. Why: most-posted faceless format, only mid performance (views index 88, faceless.so C); original script mandatory.
3. **Stick/meme explainer** (30-45 s). 0-2 s absurd question; 3 steps of ~10 s; punchline. Src: drawn figures/memes we own. Text: big labels + captions. Audio: brisk TTS, pops. Why: top views index 212 (faceless.so C).
4. **Story slides** (6-10 slides; video 2-4 s each, or carousel). Slide 1 cliffhanger; one sentence per slide; last asks a question. Src: stock/AI stills. Audio: mood bed. Why: index 164 (C). Caution: needs real narrative (YouTube rule); Photo Mode earns no TikTok Rewards.
5. **Science/space "what if"** (35-60 s). 0-3 s "What if X?"; escalate by time step (1 s → 1 day → 1 year); resolve. Src: AI clips (not passable as real events). Text: time stamps. Why: top Shorts niche, 104K median (Vidio, C) [link](https://www.vidio.ai/blog/article/faceless-youtube-channel-ideas-niches-ranked-by-views).
6. **History mini-doc / then-vs-now** (45-75 s). Hook fact; 3-5 dated beats; "today" shot. Src: public-domain/stock + labeled AI reconstructions. Text: year stamps. Audio: narration. Why: #2 niche 79K (C).
7. **Ranked countdown** (30-60 s). 0-3 s "#1 will surprise you"; 5 items x 6-10 s; #1 held longest. Src: stock/AI. Text: rank badge. Audio: TTS + tick. Why: built-in open loop. Needs original commentary.
8. **Scale comparison** (20-40 s). Smallest → largest, 2-3 s each, steady zoom. Src: AI/drawn assets. Text: name + number. Audio: rising bed. Why: curiosity to see the end.
9. **POV scene** (8-15 s). One first-person take; "POV: you ..." from frame 0; reveal at ~60%. Src: single AI video clip. Audio: ambient SFX. Why: short, high completion; cited as peaking (C).
10. **Serial micro-drama** (45-90 s/episode). 0-3 s recap/conflict; 3 scenes; cliffhanger; "Part N". Src: AI clips with locked character refs. Text: captions + episode tag. Audio: voices + score. Why: TikTok Next 2027 pushes series/lore (B) [link](https://ppc.land/three-seconds-of-fame-is-over-tiktok-tells-brands-in-its-2027-forecast/); AI fruit drama passed 300M views in 2026 [link](https://en.wikipedia.org/wiki/Fruit_Love_Island).
11. **AI character vlog** (20-45 s). Greeting hook; 3-4 day moments; recurring sign-off. Src: consistent character. Audio: one fixed voice. Why: recurring character drives return (B). Needs AI profile label on Meta.
12. **Guess-the / quiz** (15-30 s). Clue; 3-2-1 timer; reveal; 3 rounds, last one hard. Src: stock crops/zooms. Text: options + timer. Audio: tick + ding. Why: participation, comments.
13. **This-or-that** (15-30 s). Split screen, 5 pairs x 3-4 s; "comment your score". Src: stock pairs. Why: comments, fast rhythm.
14. **Before/after reveal** (8-20 s). 0-1 s teaser of after; before; transition on beat; after held 3 s. Src: photo pair/AI transform. Why: payoff expectation.
15. **Seamless loop** (7-12 s). End frame and audio flow into start; final line completes the opening sentence. Src: AI clip or cycle. Why: replays add public views/watch time.
16. **Photo-dump / year recap** (10-20 s). 8-15 photos on beat; "2026 in review". Src: user/stock photos. Audio: nostalgic/holiday track (check license). Why: December seasonal peak; 2016-nostalgia (C). Low originality if stock-only.
17. **Relatable caption over b-roll** (7-10 s). One "Me when ..." line, one loopable shot, punch at 4 s. Audio: meme-friendly licensed sound. Why: shareable (sends).
18. **Myth vs fact** (30-45 s). Myth stamped; "False" at 3 s; 2 proofs; takeaway. Src: stock + diagrams. Why: tension + saves. No AI "expert" persona.
19. **Talking object/food** (20-35 s). Object complains/explains in first person; 3 gripes; button joke. Src: AI lip-sync clip. Audio: character voice. Why: novelty; clearly non-realistic.
20. **Faceless how-to** (30-60 s). Show result first; 3-5 steps with numbers; recap card. Src: screen/AI/stock. Why: faceless tutorials median 156K vs 52K on camera (Revid, biased sample, C) [link](https://www.revid.ai/blog/ai-youtube-shorts).

Avoid: narrating Reddit/others' text (YouTube reused content), fake disaster/celebrity clips, plot-free AI clip stitching. Seasonal trends expire in 1-2 weeks (C), so store an expiry date per trend.

## 5. Trend ingester data sources
| Source | Gives | Access / limits |
|---|---|---|
| [YouTube Data API](https://developers.google.com/youtube/v3/determine_quota_cost) | videos.list, stats, categories | API key; 10,000 units/day; search.list separate 100 calls/day. `mostPopular` now reflects Music/Movies/Gaming charts only (A). Policy limits in section 0 |
| [YouTube Analytics API](https://developers.google.com/youtube/analytics/metrics) | own: views, engagedViews, averageViewPercentage, audienceWatchRatio, shares | OAuth, own channel |
| [Google Trends "Trending now"](https://support.google.com/trends/answer/3076011) | rising searches; official RSS and CSV export | public; prefer this (B) |
| [Google Trends API](https://developers.google.com/search/blog/2025/07/trends-api) | 5-year scaled interest | alpha, application only |
| [Wikimedia Pageviews](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/documentation/access-policy.html) | topic spikes | free, CC0; descriptive User-Agent required (use a generic client contact) |
| [IG hashtag search](https://developers.facebook.com/docs/instagram-platform/instagram-api-with-facebook-login/hashtag-search) | top/recent media per tag | pro account + App Review; 30 unique tags / 7 days |
| [TikTok Creative Center](https://ads.tiktok.com/business/creativecenter) | trend hashtags, top ads | **manual viewing and hand entry only**; logged-out list is very limited (C) |
| [TikTok Research API](https://developers.tiktok.com/products/research-api/) | public data | eligible academic/nonprofit only; not us |
| [Commercial Content API](https://developers.tiktok.com/products/commercial-content-api) | ads library (EU data) | application |
| Reddit API | posts | restricted; new public access reportedly closed 2026-10-31 (C); skip |

Practical ingester: Trending-now RSS + Wikimedia + small YouTube API use (≤30-day TTL, no derived scores) + a manual "trend card" YAML a person fills from in-app browsing + own exports.

## 6. Creator analytics exports (match by header alias; get one real sample of each)
| Export | Columns/metrics | Conf |
|---|---|---|
| YouTube Studio > Analytics > Advanced mode, `Table data.csv` | `Content`, `Video title`, `Video publish time`, `Duration`, `Views`, `Engaged views`, `Average view duration`, `Average percentage viewed (%)`, `Thumbnail impressions`, `Thumbnail click-through rate (%)` | C [tool](https://github.com/Viprasol-Tech/claude-youtube-analytics-skills). "Stayed to watch" CSV header unverified |
| TikTok Studio (desktop) Overview / Content / Followers / Viewers (CSV/XLSX) | Overview: daily video views, profile views, likes, comments, shares. Content: title (`Video title`/`Video name`), publish time, views, likes, comments, shares, avg watch time, total play time, new followers | C [post](https://dev.to/knickman/i-exported-90-days-of-my-tiktok-analytics-and-joined-the-csvs-the-app-refuses-to-show-you-537p); exact headers drift |
| Meta Business Suite > Insights > Content > Export | Description, publish time, duration, permalink, views, reach, likes, comments, shares, saves, follows | C [tool](https://github.com/aroaxinping/instapipe); headers localized |
| IG insights API (Reels) | `views`, `reach`, `likes`, `comments`, `shares`, `saved`, `ig_reels_avg_watch_time`, `ig_reels_video_view_total_time`, `reels_skip_rate`, `total_interactions` (up to 48 h delay) | A |

## 7. Check thresholds
| Check | Metric | Pass | Platform | Conf |
|---|---|---|---|---|
| resolution | WxH | 1080x1920 (warn ≥720x1280, fail below) | all | A/B |
| aspect | w/h | 0.5625 ±0.005 | all | A |
| fps | constant fps | 23-60 (default 30) | all | A |
| codec | codec, pix_fmt, scan | H.264 High, yuv420p, progressive | all | A |
| container | MP4, moov first, no edit list | true | YT, IG | A |
| color | primaries/transfer/matrix | BT.709 SDR | all | A (YT) |
| video_bitrate | Mbps | target 8-12; fail >25 or <3 (floor H) | all | A/H |
| audio_format | codec, rate, channels, kbps | AAC-LC, 48 kHz, stereo, ≥128 | all | A |
| file_size | MB | ≤300 | all | A (IG) |
| duration_hard | s | 3-180 | all | A |
| duration_format | s | per recipe; default 12-60 | all | C/H |
| duration_rewards | s (opt-in) | 61-180 (rule is ≥1 min) | TikTok | A |
| long_music | claimable music if >60 s | none | Shorts | A |
| loudness | integrated LUFS | -14 ±1 | all | C/H |
| true_peak | dBTP | ≤ -1.0 | all | C/H |
| dead_air | silence < -50 dBFS | none >1.0 s; sound by 0.5 s | all | H |
| voice_over_music | voice minus bed, LU | ≥12 | all | H |
| black_frames | black run | ≤0.2 s; frame 0 not black | all | H |
| freeze | identical-frame run | ≤1.5 s | all | H |
| sharpness | Laplacian variance per shot | above calibrated floor | all | H |
| source_res | source short side after crop | ≥720 px (warn) | all | H |
| hook_text | first legible text | ≤0.5 s | all | H |
| hook_proposition | hook line finished | ≤3.0 s | all | A (ads guidance) |
| early_change | visual change/motion | within 1.5 s | all | H |
| shot_length | median / max static s | 1-4 / ≤5 (montage) | all | H (folklore) |
| loop_seam | SSIM last vs first frame (loop recipe) | ≥0.85 | all | H |
| safe_strict | text bbox | x 120-940, y 270-1248 (warn) | all | B/C/H |
| safe_hard | essential text bbox | x 65-940, y 192-1436 (fail) | all | B/C/H |
| text_height | cap height px | ≥40 | all | H |
| text_contrast | ratio with outline/box | ≥4.5:1 | all | H (WCAG) |
| reading_speed | chars/s on screen | ≤20 | all | H (subtitle convention) |
| caption_coverage | spoken words captioned | ≥95% | all | H |
| caption_len | chars | TikTok/IG ≤2,200; YT title ≤100, desc ≤5,000 | per | A/B |
| hashtags | count | IG ≤5 (fail); YT ≤60 (fail); TikTok 3-5 (warn) | per | B/A/C |
| mentions | count | ≤20 | IG | A |
| cover | file | JPEG 1080x1920, ≤2 MB; key content in center 1080x1440 | all | A/B |
| carousel_image | size/aspect | TikTok ≤1080p, ≤20 MB, ≤35; IG 4:5-1.91:1, ≤8 MB | TikTok, IG | A |
| ai_disclosure | realistic AI asset → disclose flag | true | all | A |
| ai_profile_label | recurring AI person → account label reminder | present | Meta | A |
| expert_persona | AI person giving health/legal/finance/political advice | none | YT | A |
| originality_dup | perceptual-hash shot overlap with prior posts | <50% | all | H (policy A) |
| narrative | slideshow has narration or story text | true | YT | A (policy) |
| foreign_watermark | other platform logo/watermark detected | none | IG, all | B/H |
| rights | every asset has source + license record | 100% | all | H |
| trend_expiry | trend card age | ≤14 days (warn) | all | C/H |

## Open items
- Exact TikTok safe-zone pixels: download the official overlay from TikTok's ads help page and measure.
- Export headers: need real sample files from the account owner.
- TikTok Creator Rewards stance on AI visuals and current Help Center text: unverified.
- Not researched: Instagram carousel item cap, stock-photo and music license terms per library.
