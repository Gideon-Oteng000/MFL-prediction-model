"""
NFL Injury Report Scraper V3
=============================
Fixed to properly capture BOTH away and home teams in each matchup

Author: NFL Prediction Model Team
Date: 2025-10-16
"""

import asyncio
import csv
import re
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

from playwright.async_api import async_playwright, Page

# Configuration
BASE_URL = "https://www.nfl.com/injuries/"
DATA_DIR = Path(__file__).parent / "data" / "raw" / "injuries"
CURRENT_SEASON = 2025
TIMEOUT = 30000

NFL_TEAM_NAMES = {
    'Cardinals', 'Falcons', 'Ravens', 'Bills', 'Panthers', 'Bears', 'Bengals', 'Browns',
    'Cowboys', 'Broncos', 'Lions', 'Packers', 'Texans', 'Colts', 'Jaguars', 'Chiefs',
    'Chargers', 'Rams', 'Raiders', 'Dolphins', 'Vikings', 'Patriots', 'Saints', 'Giants',
    'Jets', 'Eagles', 'Steelers', '49ers', 'Seahawks', 'Buccaneers', 'Titans', 'Commanders'
}


class NFLInjuryScraperV3:
    def __init__(self, season: int = CURRENT_SEASON, week: Optional[int] = None):
        self.season = season
        self.week = week or self._estimate_current_week()
        self.injuries: List[Dict] = []
        self.teams_covered = set()

    def _estimate_current_week(self) -> int:
        now = datetime.now()
        season_start = datetime(now.year, 9, 7)
        if now < season_start:
            return 1
        days_since_start = (now - season_start).days
        week = (days_since_start // 7) + 1
        return min(week, 18)

    async def scrape(self) -> List[Dict]:
        print(f"[NFL] Starting NFL Injury Scraper V3...")
        print(f"Season: {self.season} | Week: {self.week}")
        print(f"Target URL: {BASE_URL}\n")

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()

            try:
                print("[LOADING] Loading NFL injury page...")
                await page.goto(BASE_URL, wait_until="domcontentloaded", timeout=TIMEOUT)
                print("[WAIT] Waiting for injury tables...")
                await page.wait_for_selector('table', timeout=TIMEOUT)
                await page.wait_for_timeout(3000)
                print("[OK] Page loaded\n")

                await self._extract_by_matchup(page)

            except Exception as e:
                print(f"[ERROR] {str(e)}")
                raise
            finally:
                await browser.close()

        return self.injuries

    async def _extract_by_matchup(self, page: Page):
        """Extract by finding matchup sections and identifying BOTH teams"""
        print("[EXTRACT] Extracting injury data by matchup...\n")

        # Use JavaScript to find matchups and associated tables
        matchup_data = await page.evaluate('''() => {
            const results = [];
            const tables = document.querySelectorAll('table');

            // Group tables by their parent containers (matchups)
            const processedTables = new Set();

            tables.forEach((table) => {
                if (processedTables.has(table)) return;

                // Find all team names near this table
                let teamNames = [];
                let current = table;
                let attempts = 0;

                // First, try to find the matchup container
                while (current && attempts < 20) {
                    // Look for team links in this container
                    const teamLinks = current.querySelectorAll('a[href*="/teams/"]');

                    for (const link of teamLinks) {
                        const text = link.textContent.trim();
                        const cleaned = text.replace(/\\(\\d+-\\d+.*?\\)/g, '').trim();
                        if (cleaned.length > 2 && cleaned.length < 25 &&
                            !cleaned.match(/EDT|EST|PST|PM|AM|THURSDAY|SUNDAY|MONDAY/i)) {
                            if (!teamNames.includes(cleaned)) {
                                teamNames.push(cleaned);
                            }
                        }
                    }

                    // If we found 2 teams, this is our matchup container
                    if (teamNames.length >= 2) {
                        // Now find all tables within this container
                        const matchupTables = current.querySelectorAll('table');

                        matchupTables.forEach((tbl, idx) => {
                            if (processedTables.has(tbl)) return;
                            processedTables.add(tbl);

                            const rows = tbl.querySelectorAll('tbody tr');
                            const tableData = [];

                            rows.forEach(row => {
                                const cells = row.querySelectorAll('td');
                                if (cells.length >= 3) {
                                    tableData.push(Array.from(cells).map(c => c.textContent.trim()));
                                }
                            });

                            if (tableData.length > 0) {
                                // Assign team name based on table position
                                // First table = first team, second table = second team, etc.
                                const teamName = teamNames[idx] || teamNames[idx % teamNames.length] || 'Unknown';
                                results.push({
                                    teamName: teamName,
                                    rows: tableData,
                                    matchupTeams: teamNames
                                });
                            }
                        });

                        break; // Found our matchup container
                    }

                    current = current.parentElement;
                    attempts++;
                }

                // If we didn't find a matchup container, try single team approach
                if (teamNames.length === 0) {
                    current = table.parentElement;
                    attempts = 0;

                    while (current && attempts < 15) {
                        const teamLink = current.querySelector('a[href*="/teams/"]');
                        if (teamLink) {
                            const text = teamLink.textContent.trim();
                            const cleaned = text.replace(/\\(\\d+-\\d+.*?\\)/g, '').trim();
                            if (cleaned.length > 2) {
                                teamNames.push(cleaned);
                                break;
                            }
                        }
                        current = current.parentElement;
                        attempts++;
                    }

                    if (teamNames.length > 0 && !processedTables.has(table)) {
                        processedTables.add(table);
                        const rows = table.querySelectorAll('tbody tr');
                        const tableData = [];

                        rows.forEach(row => {
                            const cells = row.querySelectorAll('td');
                            if (cells.length >= 3) {
                                tableData.push(Array.from(cells).map(c => c.textContent.trim()));
                            }
                        });

                        if (tableData.length > 0) {
                            results.push({
                                teamName: teamNames[0],
                                rows: tableData,
                                matchupTeams: teamNames
                            });
                        }
                    }
                }
            });

            return results;
        }''')

        # Process extracted data
        print(f"[INFO] Found {len(matchup_data)} team tables\n")

        for data in matchup_data:
            team_name = data['teamName']
            matchup_teams = data.get('matchupTeams', [])

            # Validate team name
            if not self._is_valid_team_name(team_name):
                continue

            rows = data['rows']
            matchup_str = ' vs '.join(matchup_teams[:2]) if len(matchup_teams) >= 2 else team_name
            print(f"[TEAM] Processing {team_name} ({matchup_str}): {len(rows)} entries")
            self.teams_covered.add(team_name)

            for cell_texts in rows:
                injury_record = self._parse_cells(cell_texts, team_name)
                if injury_record:
                    self.injuries.append(injury_record)

    def _is_valid_team_name(self, name: str) -> bool:
        """Check if name is likely a valid team name"""
        if not name or len(name) < 3:
            return False

        for team in NFL_TEAM_NAMES:
            if team.lower() in name.lower():
                return True

        practice_terms = ['practice', 'participation', 'did not', 'limited', 'full']
        if any(term in name.lower() for term in practice_terms):
            return False

        time_terms = ['edt', 'est', 'pst', 'pm', 'am', 'thursday', 'sunday', 'monday']
        if any(term in name.lower() for term in time_terms):
            return False

        if name.startswith('(') or name[0].isdigit():
            return False

        return True

    def _parse_cells(self, cells: List[str], team_name: str) -> Optional[Dict]:
        """Parse cell data into injury record"""
        if len(cells) < 3:
            return None

        player_name = cells[0] if len(cells) > 0 else "Unknown"
        position = cells[1] if len(cells) > 1 else ""
        injury_type = cells[2] if len(cells) > 2 else ""
        practice_status = cells[3] if len(cells) > 3 else ""
        game_status = cells[4] if len(cells) > 4 else ""

        if not player_name or player_name.lower() in ["no reported injuries", "player", ""]:
            return None

        return {
            "player_name": player_name,
            "position": position,
            "team_name": team_name,
            "injury_type": injury_type,
            "practice_status": practice_status,
            "game_status": game_status,
            "week": self.week,
            "season": self.season,
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

    def save_to_csv(self) -> str:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        filename = f"injuries_{self.season}_week_{self.week}.csv"
        filepath = DATA_DIR / filename

        fieldnames = [
            "player_name", "position", "team_name", "injury_type",
            "practice_status", "game_status", "week", "season", "last_updated"
        ]

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            if self.injuries:
                writer.writerows(self.injuries)

        return str(filepath)

    def print_summary(self, filepath: str):
        print("\n" + "="*60)
        if self.injuries:
            print("[SUCCESS] Injury data scraped successfully")
            print(f"Season: {self.season} | Week: {self.week}")
            print(f"Total Records: {len(self.injuries)} | Teams: {len(self.teams_covered)}")
            print(f"\nTeams captured:")
            for team in sorted(self.teams_covered):
                count = sum(1 for inj in self.injuries if inj['team_name'] == team)
                print(f"  - {team}: {count} injuries")
            print(f"\nSaved: {filepath}")
        else:
            print("[WARN] No injury data found")
            print(f"Saved: {filepath}")
        print("="*60)


async def main():
    try:
        # Step 1: Scrape injury data
        scraper = NFLInjuryScraperV3()
        await scraper.scrape()
        filepath = scraper.save_to_csv()
        scraper.print_summary(filepath)

        # Step 2: Correct team assignments using official rosters
        print("\n[CORRECT] Running team name correction...")
        try:
            from injury_team_corrector import correct_team_assignments
            from pathlib import Path
            correct_team_assignments(Path(filepath))
        except ImportError:
            print("[WARN] injury_team_corrector not found, skipping team correction")
        except Exception as e:
            print(f"[WARN] Team correction failed: {str(e)}")
            print("[INFO] Raw data still available at:", filepath)

    except KeyboardInterrupt:
        print("\n[INTERRUPT] Stopped by user")
    except Exception as e:
        print(f"\n[FATAL] {str(e)}")
        raise


if __name__ == "__main__":
    asyncio.run(main())
