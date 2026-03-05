# Ask Markets — Getting Started Guide

**Version:** 1.1
**Last Updated:** 2026-03-04
**For:** Anyone running Ask Markets for the first time

---

## What Is Ask Markets?

Ask Markets is a local web application that lets you search for S&P 500 stocks using plain English. You can type something like *"US large-cap semiconductor stocks with strong growth"* and it will return the most relevant tickers from the top 100 S&P 500 companies — ranked by how well they match your description.

You can also validate any result against the company's official SEC filing to confirm the match quality.

---

## What You Need Before You Start

You need **Python** installed on your computer. To check, open a terminal and type:

```
python --version
```

If you see something like `Python 3.10.x` or higher, you're good. If you get an error, download Python from [python.org](https://www.python.org/downloads/) and install it. Make sure to tick **"Add Python to PATH"** during installation.

You also need an internet connection for the initial setup — the app fetches stock data from Yahoo Finance and (optionally) from the SEC website for validation.

---

## How to Open a Terminal

**On Windows:**
Press `Win + R`, type `cmd`, and press Enter.
— or —
Search for **PowerShell** in the Start menu and open it.

**On Mac:**
Press `Cmd + Space`, type `Terminal`, and press Enter.

---

## Step-by-Step Setup

You only need to do **Steps 1–3 once**. After that, you only need **Step 4** each time you want to use the app.

---

### Step 1 — Navigate to the Project Folder

Open a terminal and navigate to wherever you saved the **Ask Market** folder. For example:

```
cd "path\to\Ask Market"
```

Replace `path\to\Ask Market` with the actual location on your computer. For example, if it's on your Desktop:

```
cd "%USERPROFILE%\Desktop\Ask Market"
```

Or if you know the full path, paste it directly. Your terminal prompt should now show you're inside the Ask Market folder.

> **Tip — easiest way on Windows:** Open File Explorer, navigate to the Ask Market folder, then type `cmd` in the address bar at the top and press Enter. A terminal will open already in the right folder.

> **Even easier:** Just double-click **`start.bat`** inside the Ask Market folder to skip Steps 1 and 4 entirely — it starts the server automatically.

---

### Step 2 — Install Dependencies *(one-time only)*

This downloads the Python libraries the app needs. Run:

```
pip install -r requirements.txt
```

This may take 1–2 minutes. You'll see a stream of "Downloading..." and "Installing..." messages — that's normal. Wait for it to finish.

> If you see a warning about pip being out of date, you can safely ignore it, or run `python -m pip install --upgrade pip` first.

---

### Step 3 — Build the Stock Database *(one-time only)*

This step fetches company descriptions and financial data for the top 100 S&P 500 tickers from Yahoo Finance, then builds the search index. Run:

```
python build_corpus.py
```

**This takes approximately 5 minutes.** You'll see one line logged per ticker as it's fetched:

```
2026-03-04 10:00:01 [INFO] Ingesting 1/100: AAPL
2026-03-04 10:00:01 [INFO] Fetched AAPL (Apple Inc.)
2026-03-04 10:00:02 [INFO] Ingesting 2/100: NVDA
...
```

A few tickers may log a `WARNING` — that's fine, the app uses a fallback description automatically.

When it finishes you'll see:
```
=== Corpus build complete. Run: uvicorn main:app --reload ===
```

> If you ever need to rebuild (e.g. after 6 months to refresh data), run this again and type `y` when it asks if you want to rebuild.

---

### Step 4 — Start the App

**Option A — Double-click (easiest):** Double-click **`start.bat`** in the Ask Market folder. A terminal window will open and the server will start automatically.

**Option B — From terminal:** Run:

```
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8001
```

> **Why `python -m uvicorn` instead of just `uvicorn`?** On Windows, pip sometimes installs tools in a location that isn't on your PATH. Using `python -m uvicorn` bypasses that and always works.

You'll see something like:

```
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Ask Markets API started
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8001
```

**The app is now running.** Leave this terminal window open — closing it stops the app.

---

### Step 5 — Open the App in Your Browser

Open any web browser (Chrome, Edge, Firefox) and go to:

```
http://localhost:8001
```

You should see the Ask Markets interface.

---

## Using the App

### Register / Log In

On the left panel, enter your **name** and **email address** and click **Login / Register**. This creates your user account so the app can track your search history. You only need to do this once per session.

### Searching for Stocks

In the search box, type either:

- **A ticker symbol** — e.g. `AAPL` or `NVDA` (the app will return that exact stock)
- **A plain-English query** — e.g. `cloud computing software companies` or `large-cap energy stocks`

Adjust the **Top N** slider to control how many results are returned (default: 10).

Click **Search**.

Results appear in a table showing:

| Column | What it means |
|--------|---------------|
| Ticker | Stock symbol |
| Company | Full company name |
| Sector | Industry sector |
| Market Cap | Company size (in USD) |
| P/E Ratio | Price-to-earnings ratio |
| Similarity | How closely the description matched your query (%) |
| Final Score | Combined score including size and sector bonuses |
| Justification | Plain-English explanation of why this ticker matched |

### Validating Results Against SEC Filings

After a search, you can verify the top results against each company's official SEC annual filing. This gives you an independent confirmation of the match quality.

Select the tickers you want to validate using the checkboxes in the results table, then click **Validate with SEC 📊**.

This takes **5–15 seconds per ticker** (it's fetching live data from the SEC website). Each result will then show a confidence badge:

| Badge | Meaning |
|-------|---------|
| ✅ HIGH | Strong confirmation — the SEC filing aligns well with your query |
| ⚠️ MEDIUM | Plausible match — some semantic overlap |
| ❌ LOW | Weak match — the company's core business may differ from your query |

You'll also see which filing type was used:
- **10-K** — US domestic company (annual filing)
- **20-F** — Foreign private issuer (equivalent annual filing)

### Switching Users

To switch to a different user, use the **Switch User** dropdown in the left panel — it shows all registered users. Selecting one logs you in as that user and starts tracking their history.

### Viewing Your Search History

The **Recent Searches** panel (bottom of the page) shows your last 10 queries with timestamps and the tickers that were returned.

---

## Stopping the App

Go back to the terminal window where you started the app and press **Ctrl + C**. The server will stop.

---

## Restarting the App (Next Time)

You don't need to redo Steps 1–3. Just do one of:

**Easiest:** Double-click **`start.bat`** in the Ask Market folder, then open `http://localhost:8001`.

**From terminal:** Navigate to the Ask Market folder and run:

```
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8001
```

Then open `http://localhost:8001` in your browser.

---

## API Reference (Optional)

If you want to explore or test the API directly, FastAPI generates interactive documentation automatically. With the app running, go to:

```
http://localhost:8001/docs
```

This shows all available endpoints and lets you run queries directly from the browser without writing any code.

---

## Troubleshooting

**"python is not recognized"**
Python isn't installed or isn't on your PATH. Reinstall Python from [python.org](https://www.python.org/downloads/) and make sure to tick "Add Python to PATH".

**"No module named fastapi" or similar**
You skipped Step 2, or it didn't complete. Run `pip install -r requirements.txt` again.

**`pip install` fails with a pandas or numpy error mentioning "meson", "vswhere", or "metadata-generation-failed"**
This happens on Python 3.13 with older pinned versions of those packages. The `requirements.txt` has already been updated to handle this — make sure you have the latest copy of the file, then run `pip install -r requirements.txt` again. If the error persists, try: `pip install "pandas>=2.2.3" "numpy>=2.0.0" "scikit-learn>=1.6.0"` first, then re-run the full install.

**"Corpus not found" error in the browser**
You skipped Step 3. Run `python build_corpus.py` and wait for it to finish.

**"Address already in use" error**
Port 8001 is occupied by another process. Either stop that process, or change the port number in the start command to something else (e.g. `--port 8002`) and update the browser URL accordingly.

**The app starts but the browser shows nothing**
Make sure you're going to `http://localhost:8001` (not `https://`).

**Validation returns ❓ for a ticker**
The ticker's CIK wasn't found in the SEC database, or there was a temporary network issue with the SEC website. Try again — SEC EDGAR occasionally has brief outages.

---

## File Overview

```
Ask Market/
├── GETTING_STARTED.md      ← This file
├── ASK_MARKETS_SPEC.md     ← Full technical specification
├── build_corpus.py         ← Run once to build the stock database
├── main.py                 ← The web server
├── config.py               ← Settings (port, weights, ticker list)
├── requirements.txt        ← Python library dependencies
├── skills/                 ← Core logic modules
│   ├── data_ingestion.py   ← Fetches Yahoo Finance data
│   ├── embedding_builder.py← Builds the TF-IDF search index
│   ├── search_retrieval.py ← Handles search queries
│   ├── fundamentals_booster.py ← Applies market cap / sector scoring
│   ├── sec_validator.py    ← Validates against SEC EDGAR filings
│   ├── user_management.py  ← User accounts and sessions
│   └── logger.py           ← Logging and audit trail
├── static/
│   └── index.html          ← The web interface
├── tests/                  ← Automated tests
└── data/                   ← Auto-created: database, index, corpus
    ├── ask_markets.db      ← SQLite database (users, history, logs)
    ├── corpus.json         ← Fetched stock descriptions
    ├── tfidf_vectorizer.pkl← Saved search index
    └── ask_markets.log     ← Application log file
```

---

*Ask Markets — Built for the interview exercise. Questions? Check `ASK_MARKETS_SPEC.md` for the full technical specification.*
