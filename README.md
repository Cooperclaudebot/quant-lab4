# Quant Research Lab 4.0
Paper trading only. There is no broker connection and no key anywhere in this folder.

## Where it runs
GitHub runs it on a schedule: https://github.com/Cooperclaudebot/quant-lab4/actions
Dashboard: https://cooperclaudebot.github.io/quant-lab4/
**GitHub holds the real record.** Before using this folder, run `git pull`. Do not run `lab.live` here as well, or the two records will disagree.
For an emergency stop, open Actions → Paper trader → Run workflow and choose `stop`.

## Commands (run inside this folder)
| What | Command |
|---|---|
| Trade and refresh the dashboard | `python3 -m lab.live` |
| Emergency stop / restart | `python3 -m lab.live stop` / `python3 -m lab.live resume` |
| Weekly research | `python3 -m lab.research` |
| Tests | `python3 tests/test_core.py --hand`, `--peek`, `--random`; `python3 tests/test_live.py`; `python3 tests/test_explain.py` |
| See the dashboard | `python3 -m http.server 3500 --bind 127.0.0.1 --directory site`, then open http://localhost:3500 |

## How it fits together
`lab/data.py` prices and checks → `lab/strategies.py` decisions → `lab/account.py` orders, stops, limits → `lab/store.py` permanent record → `lab/export.py` dashboard files.
`lab/backtest.py` and `lab/live.py` use the same account code, so a backtest and paper trading cannot drift apart. `legacy/` holds the unchanged Lab 1.0 and 2.0 engines.

## Promotion rules
A challenger must pass every gate in `lab/validate.py`, then beat the champion on 60+ paper days, at most 10% of them late. The program picks from vetted rules and settings. It never edits its own code.
"Better than simply holding" was added after the first results were seen. It makes the rules stricter, not easier.
Weekly variations are screened only. One marked "worth a full study" has to be added to `strategies.py` by a person.

## Known limits
- Prices are free, delayed and unofficial (Yahoo). A day can be missing: 2026-12-22 was missing for ETFs when this was built.
- Trading is on daily bars only. Lab 2.0 found almost everything faster lost money after costs. Hourly charts are for viewing.
- Costs are assumptions. Taxes and interest on cash are left out.
- The stock and crypto lists are today's winners, so their past results are too good. ETFs are the fairest test.
- Every backtest uses history that has already been looked at. Only new paper days are real proof.
- Futures are scanned, not traded.
- The analyst follows fixed rules. It is not a language model.

## How it was set up on GitHub
1. A GitHub account, and a new repository holding this folder's contents. Public repositories get free standard runners. A public one also shows the code and paper results to anyone.
2. Settings → Pages → Source: GitHub Actions.
3. Actions tab → Paper trader → Run workflow. Check that it goes green.
4. Optional: a free uptime monitor link saved as the secret `HEARTBEAT_URL`. It warns you if GitHub stops starting the job at all.

GitHub can delay or drop scheduled jobs when busy, so there are four tries a day. Each run saves the record to the repository, which is also the backup. A failed run turns red, and GitHub can email you about it.
