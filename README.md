# Guitar Listener

Open a guitar recording and get its tab: which **string** and which **fret**, not only which note.

![The app showing a recording and its tab](docs/app.png)

## Run the app

The trained models are included. You need Python and [ffmpeg](https://ffmpeg.org).

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000. Choose a video, an audio file or an example, press play, and switch between the recording and what the model heard. If the notes sound right but the tab is in the wrong place, choose the **tuning**, the **capo** and the fret your **hand** sits near: the tab is written again. Nothing leaves your computer.

Without the page: `python predict.py clip.mp4 --model models/augmented/*.pt --capo 0`

## The problem

The same note exists in several places on a guitar. The open high E is also fret 5 on the B string and fret 9 on the G string. The pitch is identical, so a fraction of a second of sound is rarely enough to tell them apart.

**Does it help if the network also hears the notes before and after?**

## How it works

```
recording -> Basic Pitch (pretrained)     -> which notes, and when -+
recording -> CNN + Transformer (trained)  -> which string is likely -+-> best path -> tab
```

1. [Basic Pitch](https://github.com/spotify/basic-pitch), a small pretrained network from Spotify, finds the notes. It has heard many instruments and recordings, so it copes better with a phone than a network trained only on GuitarSet. Around it, the app brings every recording to the same volume, cuts the rumble below 70 Hz, corrects the tuning, joins repeats of a string that is only still ringing, and drops the thump of the guitar's body.
2. For our own network, the sound becomes a spectrogram (CQT): 144 pitches, two per semitone, every 23 ms. A capo shifts it down.
3. The CNN recognises patterns in about 0.16 s of sound.
4. The Transformer compares each moment with the 4.6 s around it.
5. For each string, the network gives a chance to silent, open and frets 1 to 19. Six trained networks vote.
6. Dynamic programming places every note on the neck: likely strings, reachable chords, and a hand that moves little. If you give the fret where the hand sits, that counts more than the network.
7. Each note is held for as long as its pitch rings in the recording.
8. The page plays the notes with a synthesised string (Karplus-Strong).

## Results

### Our own network

Trained on [GuitarSet](https://zenodo.org/record/3371780): 360 recordings, six guitarists. Each guitarist is tested by a model that never heard them. Mean ± standard deviation over the six:

| Model | Right note (`note_f1`) | Right string and fret (`tab_f1`) | String changes during a note (`string_jumps`) |
|---|---|---|---|
| Random forest | 0.564 ± 0.056 | 0.464 ± 0.060 | 0.014 |
| Logistic regression | 0.698 ± 0.038 | 0.577 ± 0.039 | 0.047 |
| CNN | 0.798 ± 0.030 | 0.691 ± 0.050 | 0.019 |
| Control: same size as the Transformer, no context | 0.819 ± 0.021 | 0.703 ± 0.040 | 0.022 |
| **CNN + Transformer** | **0.830 ± 0.025** | **0.739 ± 0.039** | **0.008** |

The Transformer version has twice as many parameters as the CNN. The control has exactly the same number, but each moment only sees itself. Of the 0.048 gained in `tab_f1`, 0.012 comes from the size and **0.036 from the context**. The Transformer beats the control for all six guitarists.

### On my own phone recordings

`demo_clips/` holds six videos of me playing, never used for training. Three have a correct tab in `labels/` (165 notes).

| | `note_f1` | `tab_f1` |
|---|---|---|
| Our network alone | 0.549 | 0.414 |
| **Basic Pitch for the notes, our network for the strings (used by the app)** | **0.745** | **0.408** |
| The same, and we tell it where the hand sits on the neck | **0.745** | **0.591** |

The notes improve a lot, the strings not on average: a note in the wrong place on the neck still sounds right. Basic Pitch was itself trained on part of GuitarSet, so it is only compared on my clips.

How the training of our network changes its score when it works alone:

| Training | GuitarSet: note starts | My clips: `note_f1` | My clips: `tab_f1` |
|---|---|---|---|
| Clean sound | 0.550 | 0.503 | 0.326 |
| **Random tone and noise (used by the app for the strings)** | 0.544 | **0.549** | **0.414** |
| Plucks | 0.635 | 0.484 | 0.292 |
| Plucks + high frets | 0.638 | 0.408 | 0.226 |
| Plucks + random tone and noise | **0.644** | 0.453 | 0.332 |

A note start may be 0.05 s off on GuitarSet and 0.15 s on my clips, so the columns can't be compared with each other. With three clips, small differences prove nothing.

All scores and charts are in [`training.ipynb`](training.ipynb).

## Limits

- Phone recordings are much harder than studio sound.
- It was trained on acoustic guitar in standard tuning. Other tunings are converted, but you have to choose them. Voices and other instruments confuse it.
- The string is often a guess: without the hand position, the right note can be written in another place on the neck.
- In strummed chords, some of the inner strings are missed.
- The six guitarists of GuitarSet play the same 30 pieces: the test player is new, the music isn't.

## Computing needs

| | |
|---|---|
| Size | CNN: 220,000 parameters. CNN + Transformer: 485,000 (2 MB) |
| Training | about 5 minutes per model on a T4 GPU |
| Use | no GPU needed: about 2 s for a 27 s clip, on 2 CPU cores |

## Risks

- **Wrong tabs look as convincing as right ones.** The app shows no confidence, so check the result by ear and by hand.
- **Copyright.** A tab of a song someone else wrote may need permission before you publish it.
- **Privacy.** Uploaded recordings are deleted right after they are read.
- **Bias.** Six guitarists and one style of recording don't represent every player, guitar or genre.

## Train it again

Open [`training.ipynb`](training.ipynb) on Kaggle or Colab with a T4 GPU and set `TRAIN = True`. One model at a time:

```bash
python prepare.py                           # needs GuitarSet in data/annotation and data/audio_mono-mic
python train_baseline.py --test-player 0
python train.py --context transformer --test-player 0
```

`--context` is `none` (CNN), `alone` (control) or `transformer`. Add `--augment`, `--plucks` or `--move` for the other versions.

To add a correct tab for a clip: `python match_tab.py demo_clips/clip.mp4 tab.txt --capo 0 --tuning "Standard"`. It finds each written note in the recording without using the network, so the comparison is fair.

Tests: `python -m pytest`

## Files

| | |
|---|---|
| `app.py`, `web/` | the app |
| `predict.py` | recording to tab |
| `listen.py` | finding the notes and placing them on the neck |
| `match_tab.py` | correct tab to recording, and how long notes ring |
| `tabs/` | spectrograms, networks, scores |
| `prepare.py`, `train_baseline.py`, `train.py` | training |
| `score_guitarset.py`, `score_clips.py` | scoring |
| `results/` | the scores of every model |

## Credits

Basic Pitch: Bittner et al., ICASSP 2022, Apache 2.0 (`models/basic_pitch/LICENSE`). Data: GuitarSet (Xi et al., ISMIR 2018), CC BY 4.0. The idea of one answer per string from a CNN comes from TabCNN (Wiggins & Kim, ISMIR 2019); the code here is new. Font: Bricolage Grotesque (`web/FONT_LICENSE`).
