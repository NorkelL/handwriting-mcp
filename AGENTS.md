# AGENTS.md: guide for coding agents (Claude Code & co.)

This repository is a handwriting MCP server that the user fine-tunes on their own handwriting. When the user
asks you to set it up (or to train, review, host, ...), **walk them through the steps below interactively**.
Do the technical work yourself; ask the user only for what needs a human (writing on the tablet, exporting from
Goodnotes, choosing a style, secrets/accounts, sudo).

The README explains everything for humans; this file adds what *you* need to know to guide them.

## Ground rules

- **Personal data stays local.** Recordings, notebooks, review files, models, styles and `.env` are git-ignored.
  Never commit them, never upload them anywhere, never paste their content into external services.
- Ask before anything that needs `sudo`, changes the firewall, installs system packages, or exposes a port to
  the internet. Explain what it does and how to undo it (e.g. remove the firewall rule afterwards).
- Long-running things (recording server, training, HTTP server) run in the background; check on them with
  their output/log files instead of blocking.
- Report honestly: if training or a test fails, show the relevant output.
- Talk to the user in their language; everything in the repo stays English.

## Network access

Setup and hosting download things from the internet. If your sandbox, firewall or permission settings restrict
network access (e.g. Claude Code's sandbox / network allowlist), the user must allow these domains first,
otherwise `setup.sh` fails with connection or permission errors. Tell the user which ones and why:

| domain | needed for |
|---|---|
| `raw.githubusercontent.com`, `github.com` | base model + base styles (`scripts/download_base_model.py`), uv's Python builds, `git clone` |
| `download.pytorch.org` | PyTorch (CUDA / ROCm / CPU builds) |
| `pypi.org`, `files.pythonhosted.org` | Python dependencies |
| `astral.sh` | only to install uv itself |
| `registry-1.docker.io`, `auth.docker.io`, `production.cloudflare.docker.com` | only for Docker builds (python base image, cloudflared) |
| `*.cloudflare.com`, `*.argotunnel.com` | only for the Cloudflare Tunnel |

If a download fails, check this first before debugging anything else. Training and serving need no internet.

### Network access when *using* the tools (HTTP mode)

Tool calls go through MCP, but the generated files do not: in HTTP mode the tools return download links
(`<HANDWRITING_PUBLIC_URL>/f/<file>`, e.g. PNG/SVG/PDF/.goodnotes) and only a small preview image comes back
inside the MCP response. Whenever the client's agent fetches such a file (to save it, embed it in a document,
pass it to another connector, or upload it to Goodnotes), that is a normal web request from the agent's own
environment, not an MCP request. So the user's server domain must be allowed there too:

- **claude.ai / Claude apps:** Settings -> Capabilities -> code execution / file creation -> allow network egress
  and add the server domain (e.g. `handwriting.example.com`) to the allowed domains.
- **Claude Code:** allow web fetches to that domain (permission prompt or `WebFetch(domain:handwriting.example.com)`
  in the allow list) and, if the sandbox is on, add the domain to its network allowlist.
- **Other agents/clients:** whatever outbound-domain allowlist they use.

Tell the user this when you set up HTTP hosting. Symptom when it's missing: the tool succeeds and shows a preview,
but downloading the file fails (blocked / 403 from a proxy / "domain not allowed").

## Step 0: find out the situation (ask, briefly)

1. GPU? (NVIDIA / AMD / none -> training needs a GPU; without one they can still use the base styles.)
2. Which training data: a tablet with a stylus for the **recording website**, Goodnotes notebooks with lots of
   handwritten text for the **notebook route**, or both? Both is best.
3. Language of their writing (prompt set `en` or `de`; others: see "Other languages" below). For German also set
   `HANDWRITING_SPELLOUT=de` (in `.env`, or as `env` of the stdio server), so symbols the model can't write well
   (`€ % &`) are spelled out as "Euro/Prozent/und" instead of "Euro/percent/and".
4. Where will they use it: Claude Code/Desktop on this machine (stdio), or claude.ai / other devices (HTTP,
   needs hosting)? This decides step 5.

## Step 1: setup

```bash
scripts/setup.sh                       # auto-detects cuda / rocm / cpu; force with --gpu
.venv/bin/python scripts/smoke_test.py # must end with "OK"
```

- Look at the output: "GPU available: True" is needed for training. If the detection picked the wrong build,
  rerun with `--gpu`. On AMD, ROCm must be installed on the system and the GPU supported by ROCm.
- Missing `libcairo` / `pdftoppm`: tell the user the package for their distro (apt: `libcairo2 poppler-utils`,
  pacman: `cairo poppler`, dnf: `cairo poppler-utils`, brew: `cairo poppler`) and ask before installing.
- Show the user one preview from `out/smoke/` (base style 7) so they see what the system does.

## Step 2a: recording website

```bash
.venv/bin/python scripts/recorder/server.py --lang en    # run in the background; prints http://<ip>:8765
```

- The tablet must reach that address (same network). If it doesn't load, the firewall blocks port 8765: propose
  a temporary rule for the local subnet only (e.g. ufw: `sudo ufw allow from 192.168.1.0/24 to any port 8765`;
  firewalld/nftables equivalents), and remind them to remove it afterwards.
- Tell the user: write each prompt on one line, naturally (not extra neat), with the stylus; the first ~30 prompts
  hold the rare characters. *Edit text* if they wrote something else, *Split* if the line is too long.
  Aim for **40-60 lines** (more is better; 20-30 already gives a recognizable style together with notebook data).
- Progress: `ls data/recordings | wc -l`. Quality check of a few recordings is not needed; the loader resamples
  and normalizes them.
- Stop the server when they are done.

## Step 2b: notebook route (Goodnotes), including YOUR review

Ask the user to export notebooks (Goodnotes -> Share -> Export -> format "Goodnotes") and put them into
`data/notebooks/` (or upload on `http://<ip>:8765/files` while the recorder runs). Best: notebooks with lots of
running text in one language; skip ones that are mostly formulas, tables or drawings.

```bash
.venv/bin/python scripts/notebook_extract.py data/notebooks/<Name>.goodnotes
.venv/bin/python scripts/notebook_candidates.py --name <Name> [--model <model>]
.venv/bin/python scripts/notebook_review.py sheet <Name> 0
```

- "no recognized handwriting found": Goodnotes hasn't indexed it. The user should open the notebook in Goodnotes,
  check that searching for a handwritten word finds it, then export again.
- `--model` (only if a model exists, e.g. after training on recordings): pre-filters by how well text fits the
  strokes. It is strict (in testing it kept ~20 % of the segments, fewer errors among them) and does NOT replace
  the review. Without `--model` you get all geometrically valid segments (more data, more review work).
- `notebook_candidates.py` refuses to overwrite candidates that already have a `review.json`, because the
  review refers to segment numbers. Apply the review first; start over only with `--force` (old review invalid).

### How to review (this is the critical part)

Goodnotes' recognition is wrong very often. Unreviewed data ruins the model. You are the "separate AI" that
checks it:

1. Render a sheet (`notebook_review.py sheet <Name> <k>`) and **look at the PNG with your image/file-reading
   tool** (e.g. Claude Code's Read tool on `out/review/<Name>_<k>.png`). Each entry shows `[index] recognized
   text` in red and the handwriting in black below it.
2. For every entry compare the red text with the strokes, **word by word and character by character**:
   capitalization, punctuation, umlauts, hyphens, numbers, missing/extra words, word order.
3. Record only deviations in `data/notebook_units/<Name>.review.json`:
   ```json
   {"reviewed_upto": 20, "fix": {"3": "exact text as written", "7": null}}
   ```
   - correct entries: not listed;
   - wrong but legible: `"index": "the text exactly as written"`;
   - illegible, crossed out, cut off, partially a different line, formula/drawing, or you are unsure: `null`.
   - `reviewed_upto` = index of the last checked entry + 1 (exclusive). Keep the existing `fix` entries when
     you continue with the next sheet; only add to them.
4. Repeat for all sheets (`notebook_review.py status <Name>` shows progress and the next sheet), then
   `notebook_review.py apply <Name>`.
5. When in doubt, drop. 200 clean segments beat 400 noisy ones. Without `--model` expect to correct or drop more
   than half of the entries (in testing: 14 of the first 20); with `--model` roughly 30-50 %. That is normal.
6. After the first sheet, show the user 2-3 of your corrections (with the sheet image) so they can confirm
   your reading of their handwriting (e.g. a letter that looks like another one in their writing). Note such
   quirks and apply them consistently.

Large notebooks have many sheets; review them all (or as many as the user wants; `reviewed_upto` makes partial
reviews valid). Sheets are independent, so you may parallelize with sub-agents if available. Give each one the
rules above and let it write its own fix list; you merge them into the single review.json.

## Step 3: training

```bash
.venv/bin/python scripts/finetune.py --name <model> > out/train-<model>.log 2>&1   # in the background
```

- Needs ≥ 10 lines/segments; 40+ recommended. Default 1500 steps, checkpoint = best validation.
- Check the log every few minutes. Reference values from the author's runs: start val NLL ≈ -1.5, after
  150-200 steps ≈ -2.2 to -2.4, best ≈ -2.3 to -2.6 (more data -> lower). Validation stops improving after a few
  hundred steps with small datasets; that's fine. Speed ≈ 1.5 s/step on an RX 7800 XT.
- The machine must not go to sleep during training (on ROCm the GPU hangs after resume). If the log stops
  advancing, check `nvidia-smi` / `rocm-smi`; the best checkpoint so far is already saved.
- `--steps` can be lowered (e.g. 800) for small datasets; nothing else usually needs tuning.

## Step 4: pick the style

```bash
.venv/bin/python scripts/pick_styles.py grid <model> 16      # -> out/styles_<model>.png
```

Look at the image, shortlist the 2-3 most legible and natural candidates (watch for: missing words, wobbly
baseline, wrong letters in the special-character line), show them to the user and let them choose. Then:

```bash
.venv/bin/python scripts/pick_styles.py save <model> <id> <style-name> --default
.venv/bin/python scripts/smoke_test.py
```

Optionally save 1-2 more styles without `--default` as alternatives.

## Step 5: hosting (adapt to the user's situation)

The server is a plain MCP server; pick what fits, and adapt freely: other reverse proxies, ports, service
managers, NAS app formats are all fine. Keep these invariants:

- the MCP path contains a long random secret (`HANDWRITING_MCP_SECRET`, e.g.
  `python3 -c "import secrets; print(secrets.token_urlsafe(24))"`), stored only in the git-ignored `.env`;
- `HANDWRITING_PUBLIC_URL` is set whenever clients are not on the same machine, so tools return download URLs;
- the mounted folder must contain `weights/`, `data/base_styles/`, `models/`, `data/styles/`,
  `data/config.json` and `data/goodnotes_templates/` (training data is not needed for serving);
- serving needs no GPU (~300 MB RAM, a few seconds per request on a small CPU).

Common setups:

| situation | do this |
|---|---|
| Claude Code / Desktop on this machine | `claude mcp add --scope user handwriting -- "$PWD/bin/handwriting-mcp"` (stdio, nothing to host; add `-e HANDWRITING_SPELLOUT=de` etc. for settings) |
| other devices in the home network | `.env` + `docker compose up -d --build` or `scripts/serve_http.sh` (systemd user service if no Docker); URL `http://<ip>:8770/mcp/<secret>` |
| claude.ai (needs public HTTPS) | Cloudflare Tunnel: `docker compose --profile tunnel up -d --build`, public hostname -> `http://handwriting:8770`; alternatives: Tailscale Funnel, Caddy/nginx with TLS, a VPS |
| NAS (TrueNAS, Unraid, Synology) | use docker-compose.yml as a template with absolute paths for the volume; copy the needed folders (list above) to the NAS |

Training machine != server: copy `models/<model>.pt`, `data/styles/`, `data/config.json` (and templates) over.
Verify with `scripts/smoke_test.py --http <url>`, then add the URL to the client (claude.ai: Settings ->
Connectors -> add custom connector). For Goodnotes output ask the user for a one-page template export
(README, "Goodnotes output").

## Other languages

The extended alphabet is in `src/handwriting/alphabet.py` (English letters + German umlauts/ß + symbols).
For another language: write a `prompts/<lang>.json` (same format, 100+ lines, rare characters first) and check
it with `scripts/check_prompts.py`; characters outside the alphabet need to be added to `EXTRA` in
`alphabet.py` (and an initial look-alike in `INIT_FROM` in `scripts/finetune.py`) before training.

## Troubleshooting

- Output has missing/repeated words: attention drift; generate again with another `seed`, or raise `neatness`.
- Characters replaced (warnings in tool output): the style's model doesn't know them; more recordings with them.
- `torch.cuda.is_available()` False after setup: wrong PyTorch build or driver; rerun `scripts/setup.sh --gpu ...`.
- Goodnotes import fails: template must be a single page with at least one stroke, exported as "Goodnotes".
