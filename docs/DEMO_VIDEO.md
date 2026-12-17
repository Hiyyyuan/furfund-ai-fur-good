<!-- Demo video script, 2026-12-17. Target 2:40 (limit 3:00), voiceover
     ~400 words at ~150 wpm. Record screen at https://hiyyyuan.github.io/furfund-ai-fur-good/
     (mobile width looks best), captions burned in, upload unlisted/public
     YouTube and paste URL into WRITEUP.md + Kaggle Media Gallery. -->

# FurFund demo video — script & shot list (≤3:00)

## Voiceover script (read verbatim; ~2:40 at natural pace)

**[0:00]** "Kittens get adopted in days. Older, mixed-breed animals wait
months — and every month of waiting costs their shelter food, vaccines
and boarding. FurFund finds the pets who will wait longest, and funds
them first."

**[0:18]** "We trained a model on fourteen thousand nine hundred and
ninety-three real PetFinder listings. It predicts the chance a pet waits
thirty-one days or more. In our data, half of all pets do — and pets
with no photo wait seventy-two percent of the time. The model spots them
on day one, while help is still cheap."

**[0:42]** "This is the live demo. Sixteen real pets from the competition
test set, ranked by lag-risk. Angel here: seventy-nine percent chance of
waiting over a month. Not because she's any less lovable — because pets
like her are the easiest to scroll past."

**[1:02]** "So we don't ask for a vague donation. We ask for a concrete
need: twenty ringgit of food for a week, a hundred and twenty for
vaccination, two hundred and fifty for neutering. Pick a tier — this is a
demo checkout, no real payment — and in production the money is released
to the verified shelter against receipts, and the donor sees the update."

**[1:30]** "Many rescuers can't write marketing copy. So every pet gets
an AI story assistant. One tap drafts her story from her real listing —
in English or Chinese, three versions, ready to copy. The demo runs this
in the browser; production uses a server-side language model with the
same fields."

**[1:55]** "Shelters list a pet and its need in under a minute. The model
scores it instantly, the story writes itself, and the pet joins the feed
ranked by need — not by cuteness."

**[2:12]** "And it is cheap. The whole system is a static site with
batch-scored listings: roughly zero to twenty-one ringgit per thousand
monthly users. The real cost is payment fees — about five percent. If
just half a percent of users give fifty ringgit, a thousand users raise
two hundred and fifty ringgit a month. Break-even is less than one donor."

**[2:38]** "Our model scores 0.732 AUC in five-fold cross-validation, up
from a 0.702 baseline — validated honestly, no leakage, code and notebook
public. FurFund: the pets waiting longest, funded first."

## Shot list (screen actions, in order)

| Time | Screen | Action |
|---|---|---|
| 0:00–0:18 | Hero | Open demo, slow scroll to pet grid |
| 0:18–0:42 | Pet grid | Filter "Highest lag-risk"; hover lag-risk tags |
| 0:42–1:02 | Angel card (79%) | Scroll to Angel, pause on photo + tag |
| 1:02–1:30 | Donate dialog | Tap Donate → select RM 120 tier → confirm demo checkout → close |
| 1:30–1:55 | AI story dialog | Tap ✨ AI story → switch English/中文 → "Another version" → Copy |
| 1:55–2:12 | Shelter dashboard | Bottom nav "Shelters" → fill name/need/target → Preview listing → back to grid top |
| 2:12–2:38 | How it works + cost card | Bottom nav "How it works", pause on ≈RM 0–25 card |
| 2:38–2:50 | Hero / end card | Scroll top; end card: FurFund + demo URL + GitHub URL |

## Production checklist

- [ ] Record at 1080p, mobile-width window (~430px) centred, cursor visible
- [ ] Voiceover recorded separately, normalised; background music optional, low
- [ ] Burn in English captions (script above); check "RM" read as "ringgit"
- [ ] Verify Angel's on-screen risk matches script (79% after v2 rescore;
      re-check if model changes again)
- [ ] Export ≤3:00, upload to YouTube, paste URL into WRITEUP.md and the
      Kaggle Media Gallery; keep video public through judging
- [ ] Cover image: hero screenshot (pet grid + headline) for Media Gallery
