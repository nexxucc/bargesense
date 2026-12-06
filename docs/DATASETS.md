# Datasets, licences and credits

| Set | Used for | Source | Licence (where stated) |
|---|---|---|---|
| IndicVoices, Hindi, conversation scenario (AI4Bharat) | main Hindi speech, train/val/test | Hugging Face `dianavdavidson/indic_voices_only_conversation`, `data/train-00000` to `00007` of 29 (about 1.55 GB) | CC BY 4.0 on the original `ai4bharat/IndicVoices`; the subset re-upload states no licence of its own |
| HiACC adult (Hinglish) | Hinglish speech | Kaggle `saisumathappala/acc-hinglish` (re-upload; licence listed there as unknown). Original: Zenodo record 15551669 | CC BY 4.0 (Zenodo record) |
| DEMAND, channel 1 of 7 environments | noise for call simulation | Zenodo record 1227121 | CC BY 4.0 (Zenodo record) |
| InfoBay Hindi call-centre sample | inspected, **not used** (see research/DATA_AUDIT.md) | Kaggle `infobayai/audio-call-center-hindi` | CC BY 4.0 (Kaggle) |

Audio from these sets is not redistributed in this repository.

## Credits
- T. Javed et al., "IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages", 2024, arXiv:2403.01926. AI4Bharat.
- S. Singh, M. Singh, V. Kadyan, "HiACC: Hinglish adult & children code-switched corpus", Data in Brief, 2025, doi:10.1016/j.dib.2025.111886; data doi:10.5281/zenodo.15551669.
- J. Thiemann, N. Ito, E. Vincent, "DEMAND: a collection of multi-channel recordings of acoustic noise in diverse environments", 2013, Zenodo record 1227121.
- InfoBay AI, "call center audio dual channel hindi", Kaggle.

## Changes made to the audio
Resampled to 8 kHz for the telephony simulation, cut into short clips, gain changed and noise mixed in.

## Noise files
`data/noise/demand_<ENV>.wav` for PCAFETER, OOFFICE, DKITCHEN, STRAFFIC, PSTATION (`_ch01` suffix), TMETRO, OHALLWAY.
Checksums are in `data/noise/SHA256SUMS`. The train/val/test assignment is a hash of the file name, so no noise file is shared between splits.
