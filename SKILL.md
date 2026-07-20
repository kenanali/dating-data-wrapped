---
name: dating-data-wrapped
description: >
  Run a full data-journalism analysis on a dating-app data export (Hinge, and adaptable to
  Tinder/Bumble/OkCupid) to find what actually drives that person's match rate. Builds one
  feature table from the raw export, runs statistical, machine-learning, NLP, funnel,
  time-series and multivariate-regression tracks, red-teams its own findings for confounds,
  reviews the photos with vision, and ships a full private HTML report plus a rewritten
  profile, prompts, and openers. Runs end to end from a single invocation. Use whenever
  someone provides a dating-app export or asks to analyze their dating data, "why am I not
  matching", "dating wrapped", "optimize my dating profile", "what should my opener be",
  or points at a matches.json / index.html data-export folder.
tags: [data-analysis, statistics, personal-data, dating, nlp, regression, report]
---

# Dating Data Wrapped

Take one person's dating-app export and answer a single question honestly: **of the things
they control, what actually moves their match rate, and by how much?**

This is a one-shot skill. From a single invocation you locate the export, build the data,
run every track, red-team the results, and produce the deliverables. Do not stop to ask
permission between stages. Ask the user exactly one thing (below) and only if you genuinely
cannot resolve it from the data.

The output is the **full private version**: real numbers, real volume, their actual best and
worst openers verbatim, the photo review, and the prescriptive rewrite. It is written to be
read by the person whose data it is. It is not a shareable public artifact.

---

## 0. Deliverables

Produce all five. They build on each other in this order.

| # | File | What it is |
|---|---|---|
| 1 | `analysis/features.csv` + `analysis/threads.csv` | The shared feature table every track reads |
| 2 | `analysis/track_*.json`, `analysis/redteam.json` | Machine-readable results per track |
| 3 | `FINDINGS.md` | The honest written verdict: confirmed, directional, debunked |
| 4 | `report.html` | The full dashboard, 13 chapters, self-contained, opens offline |
| 5 | `profile-rewrite.html` | Photos reordered, prompts rewritten, openers to send |

---

## 1. Non-negotiables

**Honesty rules. Violate these and the analysis is worthless.**

1. Report the model's cross-validated AUC in the first section of every deliverable. On this
   kind of data it typically lands near 0.55 to 0.62, barely above a coin flip. Say so
   plainly. Behavior explains a slice of the outcome; the recipient's taste dominates and is
   **not in the export**. Frame all lift as real but bounded.
2. Nothing is "confirmed" unless two independent methods agree (for example a z-test and a
   regression coefficient with the same sign, both significant). One method agreeing with
   itself is "directional".
3. Every rate carries its N and a Wilson confidence interval. Never print a percentage alone.
4. Anything below the minimum-N threshold (section 11) is dropped, not reported with a caveat.
5. Multiple comparisons get FDR correction (Benjamini-Hochberg, `alpha=0.10`). Word-level and
   phrase-level mining will generate hundreds of tests. Uncorrected p-values there are noise.
6. **Run the red team (stage 6) before writing anything.** Findings that die there get moved
   to the debunked section, not quietly dropped.
7. Report null results as prominently as positive ones. "We tested this and it does nothing"
   is a finding and it saves the person effort.
8. Observational data is not causal. Say "associates with", not "causes". Recommend a forward
   A/B test for anything they intend to act on heavily.

**Privacy rules.**

1. The raw export is intimate personal data about the user **and about other people who never
   consented to analysis**. It stays local. Add to `.gitignore` before doing anything else:
   `matches.json`, `user.json`, `media/`, `index.html`, `*.json` at repo root, `analysis/features.csv`,
   `analysis/threads.csv`, `report.html`, `profile-rewrite.html`.
2. Never send message bodies, photos, match data, or `user.json` contents to any external
   service. Web search is allowed for platform-change context and published benchmarks only,
   with no personal data in the query.
3. Never name, quote, or characterize a specific match. Analyze the user's own behavior only.
   Aggregate everything on the other side.
4. Do not publish these files, deploy them, or offer to. If the user later asks for a
   shareable version, that is a separate scrub pass: strip photos, verbatim messages, absolute
   volume, and anything identifying, then reframe to rates and lifts.
5. Refuse if the data is not the requesting user's own export.

---

## 2. Stage 0: Preflight

```bash
ls -la                      # find the export root
```

A Hinge export root contains: `index.html`, `matches.json`, `user.json`, `prompts.json`,
`media.json`, `subscriptions.json`, `prompt_feedback.json`, `match_notes.json`,
`selfie_verification.json`, and a `media/` directory. Other apps differ; see section 12.

If `matches.json` is missing, that is the one blocker. Ask the user for the export path, and
if they do not have one, give them the request path: Hinge does it in-app under Settings →
Download My Data, and delivery takes a few days.

Set up the environment:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -q pandas numpy scipy scikit-learn statsmodels shap pillow
```

Write `.gitignore` per the privacy rules. Create `analysis/`.

Then print a one-screen inventory before analyzing: record count, date range, likes, matches,
messages, photos. This is the sanity check that the parse worked.

---

## 3. Stage 1: The schema map

This is where naive parses go wrong. Get it right once.

`matches.json` is a **flat array of records, one per person you interacted with**. Each record
holds only the keys that apply to it. There is no id, no name, no recipient attributes.

```
record = {
  "like":  [ { "timestamp": ISO8601, "like": [ { "comment": str } ] } ],   # outgoing like(s)
  "match": [ { "timestamp": ISO8601 } ],                                    # they matched back
  "chats": [ { "timestamp": ISO8601, "body": str } ],                       # YOUR sent messages
  "we_met":[ { "did_meet_subject": "Yes"|"No"|"Not yet" } ],                # self-reported
  "block": [ ... ]                                                          # unmatched/blocked
}
```

Five traps, each of which silently corrupts the analysis:

1. **`"match" in record` is the outcome.** A record with `like` but no `match` is a like that
   went nowhere. That is the negative class and it is most of the file.
2. **The comment is double-nested**: `record["like"][i]["like"][j]["comment"]`. Parse the outer
   `like` list, then the inner one. A single-level parse returns zero comments and the entire
   content analysis silently reports nothing.
3. **One row per person, not per like entry.** The `like` array can hold several entries when
   the user liked the same person more than once. Collapse to one row, take `min(timestamp)` as
   the like time, and keep `n_likes = len(record["like"])` as its own feature. Re-liking is a
   real behavioral variable and often a negative one.
4. **`chats` are outbound only.** Their replies are not in the export. Every conversation
   metric is one-sided. Never compute a reply rate; you cannot. Thread length is an engagement
   proxy, nothing more.
5. **`we_met` is self-reported and sparse.** Usually a small minority of matches have an
   answer. The date rate it implies is a floor, not a measurement. Caveat it everywhere.

Supporting files:

| File | Shape | Use |
|---|---|---|
| `user.json` | `account.signup_time`, `location.latitude/longitude`, `profile.*`, `preferences.*` | Tenure clock, weather join, settings audit |
| `prompts.json` | list of `{prompt, type, text, created, user_updated}` | Profile-version timeline, edit dates |
| `subscriptions.json` | list of `{subscription_name, price, currency, start_date, end_date}` | Premium windows; currency changes flag travel |
| `media.json` / `media/` | photo urls + local files | Vision review |
| `prompt_feedback.json` | `{timestamp, hinge_prompt, hinge_prompt_answer}` | Extra profile-copy history |

---

## 4. Stage 2: Derive the topic lexicon from their data

**Do not use a generic keyword list, and do not carry a lexicon between users.** The whole
value of topic analysis is that it uses this person's actual vocabulary: their pet's name,
their neighborhoods, their hobbies, the dish they cook. A generic list matches almost nothing
and produces a false null.

Build it in three steps.

1. Extract every like-comment and every sent message. Tokenize on `[a-zA-Z'’]+`, lowercase,
   drop stopwords and tokens of 2 characters or fewer. Count. Print the top 200 by frequency,
   plus 40 random full comments as context.
2. **Read that output yourself** and write `analysis/lexicon.json`. Group the person's real
   vocabulary into 8 to 14 topics. Use these families as the starting frame and rename, merge,
   split, or drop to fit what you actually see: food, travel, pets, music, film and TV, art and
   design, photography, fitness and outdoors, books and ideas, work and ambition, nightlife,
   humor, compliment, plan or invite.
3. Each topic is a case-insensitive regex alternation built from **their** words, including
   proper nouns they use repeatedly.

```json
{
  "food":   "regex alternation of the food words THIS person actually uses",
  "travel": "cities and countries THEY name, plus trip|flight|abroad|passport",
  "pets":   "their pet's name, plus dog|pup|cat"
}
```

Also derive, from the same reading, a `mechanics.json` of content moves to test. These are
structural, so they generalize across people, but seed the place list from their own text:

| Mechanic | Pattern shape |
|---|---|
| Names a specific place | their real neighborhoods, venues, cities, parks, museums |
| Invitation or CTA | `join me\|let'?s\|want to\|wanna\|down to\|come with\|we should\|shall we` |
| Contains a number or specific detail | `\d` |
| Asks a question | `\?` |
| References her, not himself | `\b(you\|your\|you're)\b` |
| Self-deprecating or playful | `haha\|lol\|confession\|guilty\|obsess\|weird` |
| Recycled gag or template | detect from stage 5, see below |

**Finding their recycled templates**: cluster the comments by near-duplicate text (normalize
whitespace and case, then group by the first 6 tokens, or use TF-IDF cosine above 0.8). Any
cluster used 10 or more times is a named template and gets its own conversion test. This is
routinely where the biggest single leak is found: a line the person believes is charming,
used hundreds of times, converting below sending nothing at all.

---

## 5. Stage 3: Build the feature table

Write `analysis/build_features.py`. This is the one script to copy near-verbatim, since the
parse traps live here. It emits one row per person-liked plus a thread table.

```python
"""Stage 0: shared analysis table. One row per outgoing LIKE, with engineered
behavior/time/text features and the match outcome. Also emits thread-level data."""
import json, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis"; OUT.mkdir(exist_ok=True)

matches = json.load(open(ROOT / "matches.json"))
TOPICS = json.load(open(OUT / "lexicon.json"))        # derived in stage 2, never hardcoded
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]")

like_rows, thread_rows = [], []
for idx, r in enumerate(matches):
    became_match = 1 if "match" in r else 0
    n_msgs = len(r.get("chats", []) or [])
    we_met = None
    for w in (r.get("we_met") or []):
        we_met = w.get("did_meet_subject")

    if "like" in r:                                   # ONE row per person, not per like entry
        like_ts, comment = [], ""
        for lk in (r.get("like") or []):
            if lk.get("timestamp"):
                like_ts.append(lk["timestamp"])
            for inner in (lk.get("like") or []):      # comment is DOUBLE nested
                if inner.get("comment"):
                    comment += " " + inner["comment"]
        comment = comment.strip()
        like_rows.append({"rec": idx,
                          "ts": min(like_ts) if like_ts else None,
                          "n_likes": len(r.get("like") or []),
                          "comment": comment,
                          "has_comment": 1 if comment else 0,
                          "match": became_match})

    if n_msgs or became_match or we_met:
        chat_ts = [c.get("timestamp") for c in (r.get("chats") or []) if c.get("timestamp")]
        bodies = [c.get("body", "") for c in (r.get("chats") or []) if c.get("body")]
        thread_rows.append({"rec": idx,
                            "match_ts": (r.get("match") or [{}])[0].get("timestamp"),
                            "first_msg_ts": min(chat_ts) if chat_ts else None,
                            "n_msgs": n_msgs, "we_met": we_met,
                            "blocked": 1 if r.get("block") else 0,
                            "first_msg": bodies[0] if bodies else "",
                            "all_msgs": " || ".join(bodies)})

df = pd.DataFrame(like_rows)
df["ts"] = pd.to_datetime(df["ts"], format="ISO8601", errors="coerce")
df = df.dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)

# time
df["date"] = df["ts"].dt.date
df["hour"] = df["ts"].dt.hour
df["dow"] = df["ts"].dt.dayofweek
df["dow_name"] = df["ts"].dt.day_name()
df["month"] = df["ts"].dt.to_period("M").astype(str)
df["year"] = df["ts"].dt.year
df["is_late_night"] = df["hour"].between(2, 5).astype(int)
df["is_evening"] = df["hour"].between(19, 22).astype(int)
df["is_weekend"] = (df["dow"] >= 5).astype(int)

# text
df["comment_len"] = df["comment"].str.len().fillna(0).astype(int)
df["comment_words"] = df["comment"].str.split().apply(lambda x: len(x) if isinstance(x, list) else 0)
df["has_question"] = df["comment"].str.contains(r"\?", regex=True, na=False).astype(int)
df["emoji_count"] = df["comment"].apply(lambda t: len(EMOJI.findall(t or "")))
df["has_emoji"] = (df["emoji_count"] > 0).astype(int)
for topic, pat in TOPICS.items():
    df[f"topic_{topic}"] = df["comment"].str.contains(pat, case=False, regex=True, na=False).astype(int)

# volume + within-day fatigue
df["daily_volume"] = df.groupby("date")["match"].transform("size")
df["within_day_rank"] = df.groupby("date").cumcount() + 1
df["within_day_frac"] = df["within_day_rank"] / df["daily_volume"]
df["volume_tier"] = pd.cut(df["daily_volume"], [0, 10, 30, 60, 1e9],
                           labels=["light(1-10)", "moderate(11-30)", "heavy(31-60)", "binge(60+)"])

df.to_csv(OUT / "features.csv", index=False)
pd.DataFrame(thread_rows).to_csv(OUT / "threads.csv", index=False)
print("likes:", len(df), "| match rate: {:.2f}%".format(100 * df["match"].mean()),
      "| commented: {} ({:.1f}%)".format(int(df.has_comment.sum()), 100 * df.has_comment.mean()),
      "| threads:", len(thread_rows))
```

**Validate before continuing.** Match rate in low single digits, comment share plausible, date
range matching `signup_time`, threads roughly equal to matches. If comments are zero, you hit
trap 2.

---

## 6. Stage 4: Analysis tracks

Run all of these. Each writes its own JSON. They are independent, so run them in parallel.

### Track A: Drivers
Two-proportion z-tests (`statsmodels.stats.proportion.proportions_ztest`) with Wilson CIs
(`proportion_confint(method="wilson")`) for: commented vs not, evening vs rest, late-night vs
rest, weekend vs rest, each volume tier, each hour. Then a `statsmodels` Logit over comment
flags, topic flags, timing flags, `daily_volume`, `within_day_frac`, reporting odds ratios with
CIs. Standardize continuous variables so each OR reads per 1 standard deviation. Cross-check
with `HistGradientBoostingClassifier` (5-fold `StratifiedKFold`, `scoring="roc_auc"`) plus SHAP
importances. **Print the CV-AUC. It is the honesty number for the whole report.**

### Track B: Text
Word frequency over comments and over sent messages. Topic to match rate with z-test, Wilson
CI, and lift versus baseline. Comment length buckets (1-3, 4-7, 8-12, 13+ words) against match
rate; check monotonicity. Question and emoji effects among commented likes only. TF-IDF plus
NMF (6 components) over message threads for an unsupervised theme map.

### Track C: Funnel
Match to thread to date. Initiation latency in hours (median, p25, p75, share within 1h and
24h). Thread-length distribution. Message-count buckets against date rate among threads with a
`we_met` answer. Flag the small N loudly and note the reverse causality: longer threads may
reflect interest rather than create it.

### Track D: Time series
Monthly like volume, match count, match rate. Spearman correlation of daily volume against
daily match rate (drop days with fewer than 3 likes). Within-day fatigue: match rate by
position-in-day quintile, and first 10 likes versus the rest. Overlay profile-edit dates from
`prompts.json`.

### Track E: Optimization
Match rate by day of week, by hour, by day-part (late-night 2-5a, morning 6-10a, midday
11a-1p, afternoon 2-5p, evening 6-10p, late 11p-1a), and a day-part by day-of-week heatmap
suppressing cells below the minimum N. Then the **empirical optimal recipe**: filter to the
combination of significant levers (commented + high-converting topic + long comment + best
day-part + not worst day-part) and report its real N, rate, CI, and lift. Also report a relaxed
higher-N version. Then a model-predicted ceiling from the logistic, labelled as an optimistic
upper bound, never as a target.

### Track F: Deep mining
The highest-yield track. All of it runs **among commented likes only**, so the word effect is
isolated from the comment effect.

- **Word-level lift**: for every word appearing in at least the minimum-N comments, compare
  match rate with and without. FDR-correct across all words.
- **Phrase (bigram) lift**: same, on bigrams.
- **Named template performance**: each recycled template from stage 2, versus the commented
  baseline **and** versus the no-comment rate. A template converting below the no-comment rate
  is an active leak and belongs in the headline.
- **Personalization**: comments referencing her versus comments about himself.
- **Comment mechanics**: each mechanic from stage 2, with lift and p.
- **Emoji count buckets**: none, 1, 2+.
- **Compounding**: does comment + best-time stack, or is one absorbed by the other? A 2x2 of
  rates answers it.
- **Re-like effect**: `n_likes == 1` versus `n_likes > 1`.
- **Learning curve**: match rate by year.
- **Profile-edit impact**: match rate within 14 days of a prompt edit versus other days.
- **Performance-weighted word cloud**: word, count, rate, lift, at a lower frequency floor.
  Size by count, color by lift. Feeds the report.

### Track G: Profile versions
Build a per-slot version timeline from `prompts.json`, each version active until the next
version of the same slot starts. For every version with enough likes in its window, compute
its match rate **detrended against the yearly rate**, since the year trend otherwise decides
the ranking. Report best and worst by detrended relative performance.

### Track H: External and account context
- **Weather (optional, usually null)**: pull daily history for their coordinates from
  `user.json` via the Open-Meteo archive API, `https://archive-api.open-meteo.com/v1/archive`
  with `latitude`, `longitude`, `start_date`, `end_date`, and
  `daily=temperature_2m_max,temperature_2m_min,precipitation_sum,daylight_duration`. No key
  needed for non-commercial use (verified at https://open-meteo.com/en/docs/historical-weather-api).
  Join on date, correlate against volume and rate, test rainy versus dry. Report the null.
- **Premium windows**: from `subscriptions.json` date intervals.
- **Travel windows, derived not assumed**: flag date ranges where the subscription currency
  changes, where a prompt text mentions being in another city, or where the daily activity
  pattern shifts hard. Confirm with the user if ambiguous. Never hardcode dates.
- **Tenure**: days since `account.signup_time`, and days since the last profile edit.
- **Platform changes**: search the web for changes the app shipped inside their date range
  (limits, algorithm changes, pricing). No personal data in the query. Test each as a window.
- **Calendar**: run whatever seasonal windows apply, but expect stage 6 to kill most of them.

### Track I: Capstone multivariate
One logistic regression with everything in it at once, **with year dummies included**, so each
effect is adjusted for the others and for the trend. Report adjusted ORs with CIs and p, VIF
for multicollinearity (flag anything at 5 or above), and cross-validated AUC from both an L2
logistic and a GBM. Group variables by category (Content, Timing, Behavior, Account/External)
for the report.

The gap between raw and adjusted ORs is one of the most useful things in the whole analysis.
Effects that shrink toward 1.0 once year is controlled were mostly the trend.

---

## 7. Stage 5: Red team (mandatory)

Before writing a single word of the report, attack the findings. The dominant confound is
almost always **the year trend**: match rates on these platforms usually decline over a
multi-year account, which contaminates every aggregate that pools years, especially anything
seasonal.

```python
# Does month still matter once the year trend is removed?
import statsmodels.formula.api as smf
from scipy.stats import chi2, spearmanr

full = smf.logit("match ~ C(moy) + C(year)", data=sub).fit(disp=0)
yr   = smf.logit("match ~ C(year)", data=sub).fit(disp=0)
lr   = 2 * (full.llf - yr.llf)
dfd  = int(full.df_model - yr.df_model)
p    = float(chi2.sf(lr, dfd))
# p >= 0.05  =>  the "seasonality" was the year trend. Kill the finding.

# Corroborate: correlate each month's MEAN YEAR against its match rate.
# Strongly negative => the month ranking just reflects which years fed each month.
rho, prho = spearmanr(month_table["mean_year"], month_table["rate"])
```

Then re-test every headline **within year**. Split by year and check the effect holds with the
same sign in each. Apply this to at minimum:

- any seasonal or calendar claim
- the worst-performing template (is it bad, or was it just used in a bad year?)
- the best-performing topic
- the volume effect
- anything derived from a window that overlaps a single year

A finding that flips sign across years is not robust. Move it to debunked and say why. The
red team is a headline section of the report, not an appendix. It is the part that makes the
rest believable.

---

## 8. Stage 6: Photo review

Photos are usually the largest single lever and the one variable the export cannot model, so
handle it qualitatively and say so.

Read the images in `media/` directly. Deduplicate by perceptual similarity and file size.
Score each on: full face visible, **eyes visible** (sunglasses are the most common killer),
genuine open-mouth smile versus deadpan, direct eye contact, solo versus group, subject
identifiable at a glance, framing and crop, lighting, resolution, and whether it carries an
activity or interest signal.

Then assign roles to a recommended 6, ordered, **using their own topic ranking from track B**.
Do not use a fixed template. The generic role frame is: lead (the strongest face and smile
shot, since the lead decides most swipes), a shot carrying their highest-converting topic,
a warmth shot, social proof, a full-body trust shot, and a hook shot tied to their second-best
topic. Name what to cut and why. Name the single missing photo they should go shoot, since
that is usually the highest-ROI action in the entire report.

Look for the **tell**: the systematic pattern in what they think is their best photo. It is
often that their most flattering shots hide either their eyes or their smile.

---

## 9. Stage 7: Write FINDINGS.md

Structure, in this order:

1. **The honesty flag that frames everything.** CV-AUC, what it means, the realistic ceiling
   expressed as a range, and the largest unmodeled lever.
2. **Current baseline behavior.** Match rate, volume, comment share, timing pattern,
   initiation speed, thread depth.
3. **What drives matches**, ranked by lift, each with N, rate, CI, p, and which two methods
   agreed.
4. **What does not**, with the tests that returned null. Give this real space.
5. **What died in the red team**, with the confound named.
6. **Timing.**
7. **The optimal recipe**, empirical first with real N, model ceiling second and clearly
   labelled optimistic.
8. **Photos.**
9. **Conversation to date**, caveated for one-sided data and small N.
10. **The biggest single leak.** Usually a recycled template. State it bluntly with numbers.

Lead with the answer, support with evidence. Numbers, not adjectives. No em-dashes.

---

## 10. Stage 8: Build the full report and the rewrite

### `report.html`, 13 chapters

Self-contained, opens offline, no external requests except a font. Data-journalism framing:
numbered chapters, a bold title and a standfirst per chapter, pull-quotes for the headline
numbers, charts as **SVG** (vector, crisp at any zoom) rather than canvas.

1. **The scoreboard.** Headline rates, volume, funnel, and the AUC honesty frame up top.
2. **How they actually play.** The behavioral baseline, unvarnished.
3. **What actually works.** Adjusted odds ratios from track I, grouped by category, with CIs.
4. **What does not work.** The null results, given equal visual weight.
5. **The words that win.** Performance-weighted word cloud, word and phrase lift tables.
6. **Timing.** Day-part by day-of-week heatmap, hour curve, within-day fatigue.
7. **The formula.** The empirical optimal recipe with its real N, then the modelled ceiling.
8. **The trend.** Year-over-year decline or rise, decomposed into behavior versus exogenous.
9. **Their highest-conversion openers.** Verbatim, ranked, with the rate each achieved.
10. **The photos, reordered.** The recommended 6 with roles and reasons, plus the cut list.
11. **What to change, starting tonight.** Ordered, specific, each tied to a measured lift.
12. **How we know this.** Methods, thresholds, corrections, and every limitation.
13. **The receipts.** The underlying tables so any claim can be checked.

### `profile-rewrite.html`

The prescriptive companion. Photos with roles and suggested captions. Every prompt slot
rewritten with a recommended answer plus rotatable alternates, each annotated with the measured
lever it uses. A set of ready-to-send openers grouped by topic and ordered by how that topic
converts **for this person**, with `[brackets]` marking what to swap in from her profile.
Settings and vitals audit from `user.json` `preferences` and `profile`: blank displayed fields,
distance radius, stated dating intention.

Write the openers in **their** voice, sampled from their own sent messages, not in a generic
dating-coach register. Build each from the mechanics that tested positive for them. Label them
honestly: evidence-informed, not A/B-tested, because the export contains no replies.

---

## 11. Guardrails

Scale the minimum-N thresholds to the dataset. Pick the column matching total likes.

| Test | Large (10k+) | Medium (2k-10k) | Small (<2k) |
|---|---|---|---|
| Topic to match rate | 25 | 20 | 15, directional only |
| Word-level lift | 20 | 15 | skip the track |
| Phrase lift | 20 | 15 | skip |
| Mechanic test | 30 | 20 | 15, directional only |
| Hour cell | 50 | 30 | skip, use day-parts |
| Heatmap cell | 80 | 50 | skip |
| Profile version window | 200 | 120 | skip the track |
| Year in learning curve | 150 | 100 | skip |

**Small-data mode (under about 2,000 likes).** Drop word mining, phrase mining, profile
versions, and the heatmap. Keep: comment effect, topic effect at the family level, length,
timing at day-part granularity, funnel, and the multivariate model with a reduced variable set.
Say clearly in the report which tracks were skipped and why. Fewer honest findings beat more
noisy ones.

**Also true regardless of size:** if the person almost never comments, the comment-content
tracks have no data and the report should lead with that as the finding. If they have fewer
than about 30 matches, the funnel track is anecdote and should be labelled as such.

---

## 12. Adapting to other exports

The method transfers, the schema does not. Rebuild stage 3 against the actual file, keep
everything downstream.

| App | Data shape | What changes |
|---|---|---|
| **Tinder** | `data.json` with `Usage` (daily app_opens, swipes_likes, swipes_passes, matches, messages_sent) plus `Messages` | Daily aggregates, not per-like rows. Model daily match rate, not per-like outcome. No per-like comment, so the content track moves to openers only. |
| **Bumble** | Per-account export, varies by region | Verify the shape before writing any parser. |
| **OkCupid** | Messages and match history | Rich text, thinner behavioral logs. |
| **Any app** | Needs a per-attempt outcome and a timestamp | Without both, you get description, not driver analysis. Say so rather than faking it. |

The invariants across every platform: one row per outbound attempt, a binary outcome, a
timestamp, optional text, and the year trend as the dominant confound.

---

## 13. Run order

```
Stage 0  preflight, gitignore, venv, inventory
Stage 1  schema map, validate the parse
Stage 2  derive lexicon.json + mechanics + templates from THEIR text
Stage 3  build_features.py, validate
Stage 4  tracks A through I, in parallel
Stage 5  red team, kill what does not survive
Stage 6  photo review
Stage 7  FINDINGS.md
Stage 8  report.html + profile-rewrite.html
```

Close by telling the user the three highest-leverage actions and the one number that bounds
what any of it can achieve.
