# Local models, TTS and pipelines for a CPU-only short-form video tool (checked 2026-12-24)

How verified: licenses from the repo, model card or PyPI page. Sizes marked * are HTTP content-length of the
download link (1 MB = 10^6 bytes). Nothing was benchmarked on 4 cores; speeds and TTS quality are vendor or
community claims. "Third-party ONNX" = a community conversion: pin its sha256 and test parity before trusting it.

## 1. Checks that need no model (build these first)

Present in this container's ffmpeg 6.1.1 (`ffmpeg -filters`); no `libvmaf`.

| ffmpeg filter / tool | Check |
|---|---|
| ffprobe | resolution, 9:16, fps, duration, streams, codec, bitrate |
| blackdetect, freezedetect, mpdecimate | black frames, frozen or duplicate frames |
| blurdetect, blockdetect | softness, compression blocking |
| photosensitivity, signalstats | flashing risk, exposure and color range |
| scdet | cut list, average shot length, hook (first cut time) |
| ebur128 / loudnorm, silencedetect, astats | LUFS, true peak, dead air, clipping |
| siti, entropy, cropdetect | motion/detail level, flat frames, baked-in letterbox |
| OpenCV optical flow (DIS/Farneback) | flicker and morphing via flow-warp error (heuristic) |
| librosa (ISC) beat tracker | cut-to-beat offset in montages |

## 2. Recommended models

Runtime "ORT" = `onnxruntime` (MIT, 27.8 MB wheel). HF = https://huggingface.co

| Model | Download URL (publisher) | Size | License | Runtime | Check |
|---|---|---|---|---|---|
| Silero VAD | https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx (official) | 2.2 MB* | MIT | ORT | speech presence, dead air, music ducking |
| faster-whisper tiny.en | HF/Systran/faster-whisper-tiny.en/resolve/main/model.bin (+config, tokenizer) | 75.5 MB* | MIT | faster-whisper (CTranslate2) | word timestamps, captions, script-vs-audio WER |
| faster-whisper base.en | HF/Systran/faster-whisper-base.en/resolve/main/model.bin | 145 MB* | MIT | same | better accuracy option |
| DNSMOS sig_bak_ovr | https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx (official) | 1.16 MB* | repo LICENSE CC BY 4.0 (attribute), code MIT | ORT | speech noise/quality MOS |
| YAMNet ONNX (raw 16 kHz wave in) | HF/audiomagic/yamnet-onnx/resolve/main/yamnet.onnx (third-party) | 16.1 MB* | Apache-2.0 | ORT | music/speech/silence/noise tags |
| PP-OCRv6 tiny det | HF/PaddlePaddle/PP-OCRv6_tiny_det_onnx/resolve/main/inference.onnx (official) | 1.78 MB* | Apache-2.0 | ORT or rapidocr | text boxes: safe zone, overlap, watermark |
| PP-OCRv6 tiny rec | HF/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.onnx (official) | 4.46 MB* | Apache-2.0 | ORT or rapidocr | caption typos, burned-in gibberish text |
| YuNet 2023mar | HF/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx | 0.23 MB* | MIT | cv2.FaceDetectorYN | face-safe crop, face under captions |
| SFace int8 | HF/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec_int8.onnx | 9.9 MB* | Apache-2.0 | cv2.FaceRecognizerSF | character identity drift across clips |
| MediaPipe Face Landmarker | HF/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task | 3.76 MB* | Apache-2.0 | mediapipe | eyes, mouth (jawOpen): lip-sync proxy |
| TransNetV2 ONNX (48x27 frames) | HF/elya5/transnetv2/resolve/main/transnetv2.onnx (third-party) | 31.3 MB* | MIT | ORT | shot boundaries incl. dissolves |
| CLIP ViT-B/32 vision int8 | HF/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx (third-party) | 89.1 MB* | MIT (openai/CLIP) | ORT | zero-shot quality, clip-script match |
| CLIP text int8 | same repo, onnx/text_model_quantized.onnx | 64.5 MB* | MIT | ORT + tokenizers | text side of the above |
| LAION aesthetic head (B/32) | https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_b_32_linear.pth | 3 KB* | MIT | numpy after converting .pth once | aesthetic score, best-frame/thumbnail pick |
| NIMA aesthetic / technical | HF/litert-community/NIMA-LiteRT/resolve/main/nima_technical_fp16.tflite (and _aesthetic_) | 6.45 MB* each | Apache-2.0 | LiteRT (TFLite) | lighter image quality score |
| DINOv2-small int8 | HF/onnx-community/dinov2-small/resolve/main/onnx/model_quantized.onnx | 24.4 MB* | Apache-2.0 (facebook/dinov2-small) | ORT | subject drift, near-duplicate shots |
| BRISQUE | https://raw.githubusercontent.com/opencv/opencv_contrib/4.x/modules/quality/samples/brisque_model_live.yml (+range) | 0.57 MB* | Apache-2.0 repo | opencv-contrib | no-reference photo/frame quality |
| YOLOX-s int8 | HF/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov_int8.onnx | 9.1 MB* | Apache-2.0 | ORT/cv2.dnn | subject-aware 9:16 crop |
| U2-Netp (saliency) | https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx (third-party) | 4.6 MB* | Apache-2.0 (U-2-Net) | ORT | crop focus for non-person shots |
| Beat This! small | HF/ashudesai/songbird-models/resolve/main/small0.onnx (third-party) | 10.4 MB* | MIT | ORT + own log-mel front end | beats/downbeats, better than librosa |
| MediaPipe Hand Landmarker | https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task | 7.8 MB* | Apache-2.0 (MediaPipe; card not checked) | mediapipe | weak hint for broken hands |

Smaller alternatives: whisper.cpp `ggml-tiny.en-q5_1.bin` (32 MB, MIT); Vosk small-en (41 MB zip, Apache-2.0);
Moonshine tiny ONNX (about 28 MB int8, MIT, word timestamps not confirmed); CED-tiny (HF/mispeech/ced-tiny
model.onnx 6.7 MB, tagged Apache-2.0, but the upstream CED code repo is GPL-3.0); NSFW filter
HF/Marqo/nsfw-image-detection-384 (22 MB safetensors, Apache-2.0, needs torch or an export).

## 3. Caveats per area

- **AI-generation artifacts:** I found no tiny, general, permissive artifact detector. Research detectors answer "is it AI",
  not "is it broken". VBench (Apache-2.0) is torch/CUDA oriented. Use heuristics: flow-warp error, DINOv2/SFace
  drift within a shot, OCR gibberish, face/hand landmark instability. Report as warnings, calibrate on labeled clips.
- **Video quality models:** DOVER-Mobile (9.86M params, ONNX export script) is under S-Lab non-commercial terms.
  VMAF (BSD+Patent) is full-reference: only for master-vs-delivery encode loss.
- **Lip-sync:** SyncNet code is MIT, but its download page offers the weights "for research purposes". Use a proxy:
  correlate jawOpen with the speech envelope at offsets of about +/-300 ms; report "unmeasured" with no large face.
- **DNSMOS** was built for noise suppression, not TTS naturalness. Better TTS check: Whisper round-trip WER plus
  pace (words/s), clipping and pauses. Distill-MOS (MIT, `pip install distillmos`) is an option but needs torch.
- **CLIP:** the model card calls deployed use out of scope (a usage caveat, not a license bar). L2-normalize
  embeddings before the LAION head, and recalibrate thresholds for int8.
- **Safe zones:** secondhand pixel values for platform UI conflict with each other. Keep them in a config file
  with a source and date, default to a conservative center box.

## 4. Text-to-speech

| Engine | Size | License | Install | Notes |
|---|---|---|---|---|
| **Phonon 31M** (Gradium, Oct 2026) HF/gradium/phonon-31m-en | 64.5 MB* q8 | weights Apache-2.0; `ptts` runtime MIT/Apache-2.0 | `pip install ptts` (only needs numpy) | no espeak, no torch; 24 kHz; no word timestamps; vendor: 11.6x real time on 1 M5 core; new, so audition it. Only the 31M: other Phonon sizes are CC BY-NC |
| **Kokoro-82M** v1.0 | 92.4 MB* int8 + 28.2 MB* voices (fp32 310 MB) | weights Apache-2.0; kokoro-onnx MIT | `pip install kokoro-onnx`; files from the kokoro-onnx release `model-files-v1.0` | widely treated as the quality default; kokoro-onnx **requires phonemizer (GPL-3.0) and espeak-ng** |
| KittenTTS nano 0.8 | 24.4 MB* int8 + 3.3 MB voices | Apache-2.0 | release wheel from github.com/KittenML/KittenTTS 0.8 | 8 voices; depends on espeakng_loader + misaki[en] (GPL chain). KittenTTS 2 has a custom Stellon license |
| Piper (piper1-gpl) | 63 MB* per medium voice | engine **GPL-3.0**; each voice follows its dataset license | `pip install piper-tts` | fast, robotic-to-fair; old MIT repo is archived; check every voice card |
| Pocket TTS (Kyutai) | about 100M params | code MIT; check weight/voice licenses | `pip install pocket-tts` (torch>=2.5) | voice cloning; about 2.3x real time on a 4-vCPU x86 VM |
| Supertonic 3 | about 99M params | weights OpenRAIL-M (use restrictions) | from repo | repo archived; skip |

GPL note: `misaki[en]` also pulls phonemizer-fork (GPL). For an MIT project, put TTS behind a `TTSBackend`
interface, make GPL-backed engines optional extras run by the user (subprocess), never vendor them. Default: Phonon.
Get word timings for any engine by running faster-whisper on the output and aligning to the known script.

## 5. Pipelines worth learning from (ideas only)

| Project | License | Borrow |
|---|---|---|
| [MoneyPrinterTurbo](https://github.com/harry0703/MoneyPrinterTurbo) | MIT | staged progress; captions from TTS timing with Whisper fallback; word-pop style; batch N variants; title/hashtags per output |
| [auto-editor](https://github.com/WyattBlue/auto-editor) | Unlicense | composable edit predicates (audio OR motion); cut margins; export to EDL/Premiere/Resolve |
| [editly](https://github.com/mifi/editly) | MIT | declarative JSON edit spec: clips, layers, audio tracks |
| [ShortGPT](https://github.com/RayVentura/ShortGPT) | MIT | edit as JSON blocks an LLM can write; engine per format |
| [short-video-maker](https://github.com/gyoridavid/short-video-maker) | MIT (archived 2026-12-01; Remotion dependency) | scene list {text, searchTerms}; fallback search terms; REST/MCP front |
| [Pixelle-Video](https://github.com/AIDC-AI/Pixelle-Video) | Apache-2.0 | swappable capability backends; format templates |
| [OpenShorts](https://github.com/mutonby/openshorts) | MIT core; `cloud/` commercial | pick layout per shot (track/blur-pad/split/screencast) with override; hooks grounded in the transcript |
| [OpenMontage](https://github.com/calesthio/OpenMontage) | **AGPL-3.0** | resumable checkpoints and decision log; gates before and after render; "slideshow risk" score |
| [VideoLingo](https://github.com/Huanshere/VideoLingo) | Apache-2.0 | NLP caption splitting with length limits and forced alignment |
| [video-lint](https://github.com/tz1335/video-lint) | MIT | pass / fail / **unmeasured**; TOML config; each threshold has a source and calibration status; JSON with shot/frame "where" plus fix list and run-to-run compare |
| [shorts-qc](https://github.com/DangTruong96/shorts-qc) | MIT | a gate exists only if it catches a real failure; exit codes 0/1/2; no audio stream is an error, not a pass |
| [shortform-preflight](https://github.com/lytoos7/shortform-preflight) | custom "Commercial License" | ideas only: CPS <= 18, static stretch 3.5 s, loop seam check, -14 LUFS / -1.5 dBTP defaults |

Suggested shape: `ingest -> asset manifest (provenance, license) -> plan (EDL JSON) -> plan lint -> render ->
output QC -> publish pack (video, thumbnail, caption, hashtags, report.json)`. Each check: id, input, threshold,
severity, source, and one passing plus one failing synthetic fixture (ffmpeg lavfi), so tests need no models.

Example borrowed starting thresholds (uncalibrated, from the community tools above): black > 1.5 s, freeze > 3 s,
silence gap > 2.5 s, more than 3 flashes/s, cut-to-beat error > 1.5 frames, captions > 20 Latin chars/s.

## 6. Shortlist

**Adopt now:** ffmpeg filters; librosa; onnxruntime; Silero VAD (the .onnx directly, since the pip package
requires torch); faster-whisper tiny.en/base.en (bundles `silero_vad_v6.onnx`); PP-OCRv6 tiny; YuNet; SFace;
YAMNet; DNSMOS; PySceneDetect `scenedetect-headless` 0.7.4 (BSD-3); Phonon 31M.

**Maybe later:** CLIP + LAION head; DINOv2-small; NIMA; TransNetV2; Beat This! small; Face Landmarker lip-sync
proxy; YOLOX / U2-Netp crop; Kokoro (optional extra); Distill-MOS; NSFW filter.

**Avoid (license):**
- Ultralytics YOLO (AGPL-3.0 or paid)
- InsightFace pretrained models, incl. SCRFD/ArcFace/buffalo (non-commercial research; code MIT)
- NISQA weights (CC BY-NC-SA 4.0); pyiqa / IQA-PyTorch (PolyForm Noncommercial); DOVER (S-Lab non-commercial)
- MobileCLIP weights (research only); madmom model files (CC BY-NC-SA); SyncNet weights (research wording)
- essentia (AGPL-3.0), aubio (GPL-3.0), whisper-timestamped (AGPL-3.0)
- MoneyPrinterV2 and OpenMontage code (AGPL-3.0); ViralCutter (GPL-3.0)
- Phonon 4.5/6.8/13/40M (CC BY-NC); piper1-gpl, phonemizer, espeak-ng as bundled deps (GPL-3.0)
- Remotion for larger companies (free only for individuals, non-profits, firms with 3 or fewer staff)

## 7. Install gotchas

- `mediapipe` 1.5.0 requires `opencv-contrib-python`; `rapidocr` 3.10.1 requires `opencv-python-headless`. Both
  provide `cv2`, so they can clobber each other. Make mediapipe an optional extra, or one contrib-headless build.
- `rapidocr` bundles PP-OCRv6 **small**; tiny is selected by `model_type` and downloaded on first use.
- HF returned HTTP 429 on a few anonymous requests here: the model fetcher needs retry, caching and sha256 pins.
- Do not commit weights; fetch into a cache, and keep a NOTICE with each model's license and attribution.

## Sources
- Silero https://github.com/snakers4/silero-vad · faster-whisper https://github.com/SYSTRAN/faster-whisper
- whisper.cpp https://huggingface.co/ggerganov/whisper.cpp · Moonshine https://github.com/moonshine-ai/moonshine · Vosk https://alphacephei.com/vosk/models
- DNSMOS https://github.com/microsoft/DNS-Challenge/blob/master/LICENSE · NISQA https://github.com/gabrielmittag/NISQA · Distill-MOS https://github.com/microsoft/Distill-MOS
- CED https://github.com/RicherMans/CED · https://huggingface.co/mispeech/ced-tiny · YAMNet https://huggingface.co/audiomagic/yamnet-onnx
- OCR https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx · https://rapidai.github.io/RapidOCRDocs/main/model_list/
- Faces https://github.com/opencv/opencv_zoo · https://github.com/deepinsight/insightface · https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
- Aesthetics/IQA https://github.com/LAION-AI/aesthetic-predictor · https://github.com/openai/CLIP · https://huggingface.co/openai/clip-vit-base-patch32 · https://github.com/chaofengc/IQA-PyTorch · https://huggingface.co/litert-community/NIMA-LiteRT · https://huggingface.co/apple/MobileCLIP-S0
- Video QA https://github.com/VQAssessment/DOVER · https://github.com/Netflix/vmaf · https://github.com/Vchitect/VBench
- Shots https://github.com/soCzech/TransNetV2 · https://huggingface.co/elya5/transnetv2 · https://pypi.org/project/scenedetect/
- Lip-sync https://github.com/joonson/syncnet_python · https://huggingface.co/saracen9/syncnet-v2
- Beats https://github.com/CPJKU/beat_this · https://github.com/CPJKU/madmom · https://github.com/aubio/aubio · https://github.com/MTG/essentia
- TTS https://gradium.ai/blog/release-phonon-open-weight · https://github.com/gradium-ai/xn-ptts · https://huggingface.co/hexgrad/Kokoro-82M · https://github.com/thewh1teagle/kokoro-onnx · https://github.com/KittenML/KittenTTS · https://github.com/OHF-Voice/piper1-gpl · https://github.com/kyutai-labs/pocket-tts · https://github.com/supertone-inc/supertonic · https://github.com/espeak-ng/espeak-ng
- Others https://github.com/ultralytics/ultralytics · https://github.com/remotion-dev/remotion/blob/main/LICENSE.md · https://github.com/FujiwaraChoki/MoneyPrinterV2 · PyPI JSON for package dependencies
