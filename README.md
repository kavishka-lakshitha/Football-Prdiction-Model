# Football Slip Lab: daily slip

A free daily slip at combined odds of 1.20–1.40, published as a web page.

**Test result:** slips that met the 75% target won 80.1% of the time (1,299 slips, July 2021 to September 2026, 95% interval 78.1%–82.3%). They needed 82.4% to break even, so they **lost 2.7% of money staked**. The odds range was chosen after these results were seen. Estimates only; no bets are placed.

## Set up once

1. Create a **public** repository on github.com.
2. Upload everything in this folder, including the `.github` folder.
3. **Settings → Pages → Source:** choose **GitHub Actions**.
4. **Actions → Daily slip → Run workflow.** It takes a few minutes. The page address appears in the finished run and under Settings → Pages.

It then runs at about 12:07 pm and 7:52 pm Sri Lanka time. GitHub can start scheduled runs late. The evening run only adds a slip if there is none yet that day.

If the `.github` folder did not upload: **Add file → Create new file**, name it `.github/workflows/daily-slip.yml`, and paste in that file's text.

## Optional keys

**Settings → Secrets and variables → Actions → New repository secret**

- `ODDS_API_KEY`: live 1xBet prices from the-odds-api.com
- `API_FOOTBALL_KEY`: injuries and lineups from api-football.com

Without them, the slip uses free Bet365 reference prices from football-data.co.uk.

History data: Gábor, A. (2026), Club Football Match Data, github.com/xgabora/Club-Football-Match-Data-2000-2025, built from football-data.co.uk.
