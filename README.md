# STAR: Speech Transcription, Analysis and Retrieval

Ask questions about a recording and get answers grounded in **who said what, and when**.

STAR transcribes an audio file with Whisper, works out which speaker said each sentence by lining Whisper's
timestamps up against a speaker-diarization timeline, and then answers questions about the recording with
retrieval-augmented generation (RAG) over that speaker-labelled transcript.

It is a prototype I built in November 2024: two scripts plus the notebooks I used to get there.

---

## Who said what: lining up two timelines

Whisper and speaker diarization each give half the picture:

- **Whisper** (`openai/whisper-large-v2`) returns *what* was said, as text segments with start and end times.
  It has no idea who is speaking.
- **pyannote** (`pyannote/speaker-diarization@2.1`) returns *who* is speaking when, as `(start, stop, SPEAKER_xx)`
  turns. It has no idea what they said.

`assign_speakers_to_transcription` in [`scripts/GenerateMentalMap.py`](scripts/GenerateMentalMap.py) joins them. For
every Whisper segment it measures how many seconds overlap with each diarization turn, adds the overlap up per
speaker, and gives the segment to the speaker with the most overlap:

```python
for segment in transcription:                      # Whisper: text + (start, end)
    segment_start, segment_end = segment['timestamp']
    speaker_overlap = {}
    for entry in diarization:                      # pyannote: (start, stop, speaker)
        overlap = max(0, min(segment_end, entry['stop']) - max(segment_start, entry['start']))
        if overlap > 0:
            speaker_overlap[entry['speaker']] = speaker_overlap.get(entry['speaker'], 0) + overlap
    main_speaker = max(speaker_overlap, key=speaker_overlap.get) if speaker_overlap else None
```

Consecutive segments from the same speaker are then merged into turns (`merge_speaker_segments`), and you can rename
`SPEAKER_00`, `SPEAKER_01`… to real names. The result is a transcript that reads like a script. These lines are from
a real run on `audio_samples/conversation_sample_2.mp3`, kept in
[`notebooks/02_GROK/SUMMARY.ipynb`](notebooks/02_GROK/SUMMARY.ipynb):

```text
SPEAKER_01 (0:00.00 - 0:17.00):  So, what's new Mark? How is your new job going?
SPEAKER_00 (0:18.00 - 0:28.26):  To be honest, I can't complain. I really love the company that I am working for. …
```

That speaker-labelled transcript is what the question answering searches, so an answer can say who said something,
not only that it was said.

## Asking questions: retrieval over the transcript

```text
GenerateMentalMap.py                                   VideoQ&A.py
────────────────────                                   ───────────
audio ─► Whisper ──┐                                    question
                   ├─► align ─► speaker-labelled        │
audio ─► pyannote ─┘            transcript              ▼
                                   │                 Grok rewrites it into short
                                   ▼                 transcript-style statements
                       ~300-word chunks, ~75 overlap    │
                       + a Grok summary                 ▼
                                   │                 embed statements + question
                                   ▼                 (BAAI/bge-base-en-v1.5)
                       embed each chunk ──► vectors/ ─► cosine similarity ≥ 0.78
                       (BAAI/bge-base-en-v1.5)          │
                                                        ▼
                                                     Grok answers from the
                                                     matching chunks only
```

1. **Chunking.** The transcript is cut into chunks of about 300 words that overlap by about 75, measured in whole
   transcript lines so a speaker turn is never split.
2. **Summary.** Grok (xAI's `grok-beta`, called through the OpenAI SDK in [`scripts/grok.py`](scripts/grok.py))
   writes a summary of the whole recording. It is embedded and searched like any other chunk.
3. **Query rewriting.** A question like "What does Mark think of his boss?" doesn't look like anything anyone said.
   [`scripts/VideoQ&A.py`](scripts/VideoQ&A.py) first asks Grok to turn it into a few short, neutral statements in
   the style of the transcript, then embeds those statements together with the original question.
4. **Retrieval.** Every chunk whose cosine similarity to any of those embeddings reaches 0.78 is kept.
5. **Answer.** Grok is asked to answer using only the retrieved chunks.

## Running it

The scripts read and write files in the **current directory**, so run each recording from its own folder and call
the scripts by path.

### Prerequisites

- Python 3.10 and [ffmpeg](https://ffmpeg.org/).
- A [Hugging Face](https://huggingface.co/) token whose account has accepted the terms of the gated
  [pyannote/speaker-diarization](https://huggingface.co/pyannote/speaker-diarization) and
  [pyannote/segmentation](https://huggingface.co/pyannote/segmentation) models.
- An [xAI](https://x.ai/) API key for Grok.
- A CUDA GPU is optional: Whisper and pyannote use it when PyTorch can see one, and fall back to the CPU otherwise.
  I developed STAR on an RTX 4060 Ti, with pyannote.audio 3.3.2 and torch 2.5.1.

### 1. Install

```bash
git clone https://github.com/luisgonzaleznf/STAR
cd STAR
pip install -r requirements.txt "torch==2.5.1" "torchaudio==2.5.1" "pyannote.audio==3.3.2" "transformers==4.46.2" openai scikit-learn
```

- `openai` and `scikit-learn` are imported by the scripts but missing from `requirements.txt`.
- pyannote.audio 4 renamed the `use_auth_token` argument the script passes, so pin the 3.x version STAR was built
  with, together with the torch version it ran on.
- torchaudio and transformers have to match that torch: newer torchaudio wheels fail to load against torch 2.5.1,
  and transformers 5 doesn't use it at all.

### 2. Add your keys

Create a `.env` file **in the repository root** (it is gitignored):

```bash
HUGGINGFACE_TOKEN=hf_...
XAI_API_KEY=xai-...
```

`load_dotenv()` searches from the `scripts/` folder upwards, so a `.env` in the root is found wherever you run from,
but a `.env` inside your working folder is not. Exporting both variables in your shell also works.

### 3. Prepare a working folder

Put exactly one `.mp3` or `.wav` file and a `parameters.txt` in an empty folder:

```bash
mkdir -p runs/mark && cd runs/mark
cp ../../audio_samples/conversation_sample_2.mp3 .
cat > parameters.txt <<'EOF'
num_speakers = 2
language = english
EOF
```

- `num_speakers` is how many people speak. With `1`, STAR skips diarization and keeps Whisper's timestamps only.
- `language` is passed to Whisper (`english`, `spanish`…).

### 4. Transcribe, align, chunk and embed

```bash
python ../../scripts/GenerateMentalMap.py
```

It creates its output folders (`transcription/`, `chunks/`, `vectors/`…) in the working folder. With more than one
speaker it prints the first few turns and asks whether you want to name the speakers.

### 5. Ask questions

```bash
python "../../scripts/VideoQ&A.py"
```

Quote the path: the `&` in the file name would otherwise be read by the shell. STAR introduces itself, then answers
each question you type. Stop it with `Ctrl+C`.

## Limitations

- Each merged turn keeps the start and end time of its **first** Whisper segment, so for a long turn the end time
  shown is earlier than when the speaker actually stops.
- The answer itself doesn't cite timestamps; they are in the retrieved chunks and in `transcription/<name>.txt`.
- The number of speakers has to be known in advance.
- `grok-beta` is the model xAI offered in November 2024 and is set in `scripts/grok.py`.
- Video input is sketched in the code but not implemented: give STAR the audio track.

## Repository layout

| Path | What it is |
| --- | --- |
| `scripts/GenerateMentalMap.py` | Transcription, diarization, alignment, chunking, summary and embeddings |
| `scripts/VideoQ&A.py` | The question-answering loop |
| `scripts/grok.py` | xAI client and every prompt STAR sends to Grok |
| `notebooks/` | The experiments behind the scripts: Whisper, pyannote, combining both, Grok, embeddings, FAISS, chunking |
| `audio_samples/` | Short English listening-practice clips used for testing |
| `examples/` | Copies of the two scripts kept from earlier runs (identical to `scripts/`) |
| `vectors/` | Embeddings left over from a development run; not needed to run STAR |
