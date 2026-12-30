# Guitar Tab Listener

Give it a recording of a guitar, and it writes the tab: which **string** and which **fret**, not only which note.

> **Status: proof of concept.** Trained and tested on GuitarSet. Phone recordings are still harder for it; that is the current work.

## Try the app

The trained models are included, so you don't need to train anything (needs Python and ffmpeg):

```bash
pip install -r requirements.txt
python app.py          # then open http://127.0.0.1:5000
```

Open a clip, hear what was played, then hear what the network wrote, played by a synthesised guitar (Karplus-Strong). Everything runs on your computer.

By ear you can check the **notes**, but not the **strings**: the same pitch sounds the same on every string here. Use the tab and the fretboard for that.

## The problem

The same note exists in several places on a guitar. The open high E is also fret 5 on the B string and fret 9 on the G string. The pitch is identical, so the sound alone gives only small clues.

A CNN that looks at a fraction of a second can find the right note and still keep changing its mind about the string. This project asks:

> **Does letting the model see the notes before and after (a Transformer) make the tab more accurate and more stable?**

## How it works

```
audio or video -> spectrogram -> CNN -> dense layer -> [Transformer] -> 6 answers per frame -> tab
```

Every 23 ms, the model answers one question per string: silent, open, or which fret (1 to 19)?

| Model | What it sees |
|---|---|
| Logistic regression, random forest | one frame |
| CNN + dense layer | about 0.16 s |
| CNN + dense layer + Transformer | 4.6 s |

| Control: the same Transformer, but each frame only sees itself | about 0.16 s |

The last three share the same CNN. The control has exactly as many parameters as the Transformer version, so it shows whether a gain comes from the context or only from a bigger network ([`notebooks/train_control.ipynb`](notebooks/train_control.ipynb)).

## Run it

The easiest way is [`notebooks/train_on_colab.ipynb`](notebooks/train_on_colab.ipynb) with a free GPU. Locally (needs Python and ffmpeg):

```bash
pip install -r requirements.txt
python -m pytest                              # check the code

# put GuitarSet's annotation/ and audio_mono-mic/ in data/, then:
python prepare.py
python train_baseline.py
python train.py --context none
python train.py --context alone          # the control
python train.py --context transformer
python predict.py my_clip.mp4 --model runs/cnn_transformer_p*.pt        # several models vote
python make_demo.py my_clip.mp4 --model runs/cnn_transformer_p*.pt      # video with a scrolling tab
```

To try it without the 700 MB download:

```bash
python tests/make_fake_guitarset.py data/fake
python prepare.py --audio data/fake/audio_mono-mic --annotations data/fake/annotation --out features_fake
python train.py --features features_fake --batch 4
```

## How it is evaluated

The test guitarist is never used in training. Three scores:

- **note_f1**: is the note right, on any string?
- **tab_f1**: are the string *and* fret right?
- **string_jumps**: how often a ringing note hops to another string (lower is better)

## Results

Mean ± standard deviation over the six guitarists. Each one is tested by a model that never heard them.

| Model | note_f1 | tab_f1 | string_jumps |
|---|---|---|---|
| Random forest | 0.564 ± 0.056 | 0.464 ± 0.060 | 0.014 ± 0.004 |
| Logistic regression | 0.698 ± 0.038 | 0.577 ± 0.039 | 0.047 ± 0.009 |
| CNN | 0.798 ± 0.030 | 0.691 ± 0.050 | 0.019 ± 0.005 |
| **CNN + Transformer** | **0.830 ± 0.025** | **0.739 ± 0.039** | **0.008 ± 0.003** |
| CNN + Transformer, trained with augmentation | 0.833 ± 0.023 | 0.738 ± 0.045 | 0.008 ± 0.002 |
| CNN + Transformer + plucks | 0.824 ± 0.024 | 0.729 ± 0.041 | 0.011 ± 0.002 |
| CNN + Transformer + plucks + high frets | 0.823 ± 0.020 | 0.732 ± 0.037 | 0.012 ± 0.001 |
| CNN + Transformer + plucks + augmentation | 0.823 ± 0.028 | 0.735 ± 0.048 | 0.009 ± 0.002 |

The Transformer is better than the CNN alone for **all six guitarists** (tab_f1: +0.02 to +0.09). It also has about twice as many parameters, so part of the gain could come from its size. The scores for each guitarist are in `results/`.

Augmentation (random tone and noise during training) makes no real difference on GuitarSet's clean studio sound. Its purpose is phone recordings, so it has to be judged on those: see below.

## Limits

- Silence and plain noise give no notes (`has_guitar`), but another instrument or a voice is not: the network will still try to write a tab for it.
- The six strings answer separately, so one note can be written on two strings at once. `score_guitarset.py --no-doubles` tests a rule against that. On my clips it helps some trainings and hurts others, so the app doesn't use it.
- It assumes standard tuning. With a capo, use `predict.py --capo 3`: frets are then counted from the capo.
- GuitarSet is acoustic guitar only, so electric guitar is harder.
- All six guitarists play the same 30 lead sheets. The test player is new, but the songs are not.
- The network decides again every 23 ms, so a long note can come out in pieces. `hold_notes` joins the pieces and measures in the sound how long the note rings. It doesn't change which notes the network heard.
- Without `--plucks`, the network never learns when a string is plucked again, so a chord strummed again while it rings looks like one long chord. `notebooks/train_plucks.ipynb` trains it to answer that too.

## Demo clips

`demo_clips/` holds six short videos of me playing, listed in `clips.csv`. They are **never used for training**: they test the model on a new player, guitar and phone microphone. To score them, I add the correct tab in the app (**Add the correct tab**): paste the tab I play from, and `match_tab.py` lines it up with the recording. It uses no neural network, so it doesn't favour any model. Only the matched notes are saved in `labels/`, never the pasted text. Then:

```bash
python score_clips.py --model models/*.pt              # trained on clean sound
python score_clips.py --model models/augmented/*.pt    # trained with augmentation (used by the app)
```

### Which training is best?

| Training | GuitarSet: right start, string and fret | My clips: right note | My clips: right string and fret |
|---|---|---|---|
| Clean sound | 0.550 | 0.503 | 0.326 |
| **Augmentation (used by the app)** | 0.544 | **0.549** | **0.414** |
| Plucks | 0.635 | 0.484 | 0.292 |
| Plucks + high frets | 0.638 | 0.408 | 0.226 |
| Plucks + augmentation | **0.644** | 0.453 | 0.332 |

Learning when a string is plucked clearly helps on GuitarSet, but not on average on my phone clips. There it helps the strummed song and hurts the fingerpicked ones, where it hears extra plucks. With only three clips (165 notes), these differences are indications, not proof. The first column allows 0.05 s of error, the others 0.15 s, so they can't be compared with each other.

## Credits

- Data: [GuitarSet](https://zenodo.org/record/3371780) (Xi et al., ISMIR 2018), CC BY 4.0
- One answer per string from a CNN on a CQT spectrogram: TabCNN (Wiggins & Kim, ISMIR 2019). This is a new, smaller implementation of that idea, not their code.

## Extra

`tools/find_guitar_clips.py` finds the guitar videos in a folder (it also needs `pip install transformers torchaudio`).
