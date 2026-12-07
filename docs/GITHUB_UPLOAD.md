# Uploading this project to GitHub

The repository is already initialised and committed locally. Branch `main`,
202 files, one commit. Only the push remains, and that is yours to do — it
publishes the work.

Git 2.55.0 is installed. The GitHub CLI (`gh`) is not, so these steps use the
website plus plain `git`.

---

## 1. Create an empty repository on GitHub

1. Go to <https://github.com/new> (sign in if asked).
2. **Repository name:** `cross-location-hri-intent-prediction`
3. **Description:** Cross-location generalization of human-robot interaction
   intent prediction — B.Tech research project
4. Choose **Public** or **Private**. Private is the safer default for work not
   yet submitted; you can switch it to public later from Settings.
5. **Leave every initialise option unticked** — no README, no .gitignore, no
   licence. This repository already has them, and a pre-filled repository
   causes a push conflict.
6. Click **Create repository**.

GitHub then shows a page with your repository URL. Copy the HTTPS one; it
looks like:

```
https://github.com/<your-username>/cross-location-hri-intent-prediction.git
```

## 2. Point the local repository at it

Open PowerShell and run, with your own URL:

```powershell
cd "C:\Users\kagga\OneDrive\Documents\Desktop\ML_FINAL"
```

```powershell
git remote add origin https://github.com/<your-username>/cross-location-hri-intent-prediction.git
```

## 3. Push

```powershell
git push -u origin main
```

The first push opens a browser window asking you to sign in to GitHub. Sign in
there and it will complete. If you are asked for a password at the terminal
instead, that is **not** your GitHub account password — GitHub stopped
accepting those. Create a personal access token at
<https://github.com/settings/tokens> (classic token, `repo` scope), and paste
the token as the password.

Roughly 25 MB is uploaded, so expect a few seconds to a minute.

## 4. Check it

Reload the repository page. You should see the README rendered, and the
folders `demo`, `docs`, `historical_experiment_archive`, `outputs`,
`outputs_lobby1_pruning_sweep`, `paper`, `presentation`, `report`, `src`.

---

## Making changes later

```powershell
cd "C:\Users\kagga\OneDrive\Documents\Desktop\ML_FINAL"
```

```powershell
git add -A; git commit -m "describe what changed"; git push
```

---

## Things worth knowing

**The dataset is not in the repository.** Nine files exceed GitHub's hard
100 MB per-file limit, 3.78 GB in total. `.gitignore` excludes them, so you
cannot push them by accident. `data/README.md` lists exactly what they are and
where they live. If you ever need them shared, use Git LFS (its free tier of
1 GB storage and 1 GB monthly bandwidth is not enough here) or an external
host such as Zenodo or Google Drive, and link it from the README.

**This folder sits inside OneDrive.** Git and OneDrive both watch the same
files, which occasionally produces sync conflicts in `.git`. It works, but if
you hit odd Git errors, move the folder out of OneDrive — for example to
`C:\Users\kagga\Projects\ML_FINAL` — and everything in the repository comes
with it.

**Nothing was deleted from the original project.** `Desktop\ML` is untouched,
including the raw archive, the superseded experiment runs and the virtual
environments.

**Before making the repository public**, check that you are happy to publish
the author email addresses in `paper/paper_content.py`, and note that
`docs/` records the project's full history, including the selection-bias
disclosures. Those disclosures are deliberate and should stay — they are
what makes the result honest — but you should know they are there.
