# Dating Data Wrapped

A [Claude Code](https://claude.com/claude-code) skill that turns your dating-app data export
into an honest statistical analysis of what actually moves your match rate.

It answers one question: **of the things you control, what works, and by how much?**

Point Claude at your export folder and it runs end to end from a single invocation. No
configuration, no notebooks, no copy-pasting your data into a chat window.

---

## What it does

Builds one feature table from the raw export, then runs nine analysis tracks in parallel:

| Track | Method |
|---|---|
| Drivers | Two-proportion z-tests, logistic regression, gradient-boosted trees + SHAP |
| Text | Word frequency, topic-to-match-rate, TF-IDF + NMF theme extraction |
| Funnel | Match to conversation to date, initiation latency, thread survival |
| Time series | Monthly trend, volume-versus-rate, within-day fatigue |
| Optimization | Day-part heatmap, empirical optimal recipe, modelled ceiling |
| Deep mining | Word and phrase lift with FDR correction, recycled-template detection |
| Profile versions | Per-prompt-version conversion, detrended against the year decline |
| External | Weather join, premium windows, tenure, platform-change event study |
| Capstone | One multivariate logistic with 25+ variables, year controlled, VIF, cross-validated |

Then it **red-teams its own findings** before writing a word, and reviews your photos with
vision.

## Why the red team matters

Match rates on these platforms usually decline over a multi-year account. That trend
contaminates every aggregate that pools years, and it manufactures findings that look real.

The classic false positive is seasonality. "December is my best month" is usually just an
artifact of December being fed by earlier, better years. The skill tests this explicitly with
a likelihood-ratio test of `match ~ C(month) + C(year)` against `match ~ C(year)`. If month
adds nothing once the year trend is removed, the finding is killed and moved to a debunked
section with the confound named.

Every headline gets re-tested within year. Anything that flips sign across years is not robust
and does not survive to the report.

## The honesty flag

A model over everything you control typically predicts matches at a cross-validated AUC near
0.55 to 0.62. A coin flip is 0.50.

That number goes at the top of every deliverable, because it frames all of it. How you swipe
explains a slice of the outcome. The rest is recipient-side, and it is not in your export.
Optimization gives real but bounded lift. The skill is built to tell you that plainly rather
than sell you a 10x.

Nothing is reported as "confirmed" unless two independent methods agree. Every rate carries
its N and a Wilson confidence interval. Word-level mining runs hundreds of tests, so it gets
Benjamini-Hochberg FDR correction. Null results get the same space as positive ones.

---

## Install

```bash
git clone https://github.com/kenanali/dating-data-wrapped.git \
  ~/.claude/skills/dating-data-wrapped
```

That is the whole install. The cloned folder is the skill.

## Use

```
/dating-data-wrapped
```

Or just point Claude at the folder: *"analyze my Hinge export in ~/Downloads/hinge-data"*.

## What you get

| File | What it is |
|---|---|
| `analysis/features.csv` | The shared feature table every track reads |
| `analysis/track_*.json` | Machine-readable results per track |
| `FINDINGS.md` | The written verdict: confirmed, directional, debunked |
| `report.html` | 13-chapter report, self-contained, opens offline |
| `profile-rewrite.html` | Photos reordered, prompts rewritten, openers to send |

---

## Privacy

**Everything stays on your machine.** This is the default and the skill enforces it.

- The raw export is intimate data about you **and about people who never consented to being
  analyzed**. The skill writes a `.gitignore` before it does anything else and never commits
  the export, the photos, the feature table, or the reports.
- No message bodies, photos, or profile data are sent to any external service. The only
  outbound calls are an optional public weather API using coordinates from your own export,
  and web search for platform-change context, with no personal data in the query.
- Individual matches are never named, quoted, or characterized. The analysis is about your
  behavior. Everything on the other side is aggregated.
- The output is written for you to read locally. It is not a shareable artifact, and the skill
  will not publish or deploy it.

The skill will refuse if the data is not your own export.

## Getting your data

Hinge does it in-app: Settings → Download My Data. Delivery takes a few days.

## Supported exports

Built against the Hinge export schema, which it documents in detail, including the five parse
traps that silently corrupt naive analyses (double-nested comments, one row per person rather
than per like, outbound-only chat logs, sparse self-reported meet data, and the year confound).

Adaptable to Tinder, Bumble, and OkCupid. The method transfers, the schema does not, so the
feature-builder stage gets rewritten per platform and everything downstream stays. The
invariants any platform needs: one row per outbound attempt, a binary outcome, and a
timestamp. Without all three you get description, not driver analysis, and the skill says so
rather than faking it.

## Small datasets

Minimum-N thresholds scale to your data. Under about 2,000 likes the skill drops word mining,
phrase mining, profile versions, and the heatmap, then tells you which tracks it skipped and
why. Fewer honest findings beat more noisy ones.

## Requirements

Claude Code, Python 3.9+, and `pandas numpy scipy scikit-learn statsmodels shap pillow`. The
skill sets up the virtualenv itself.

## License

MIT
