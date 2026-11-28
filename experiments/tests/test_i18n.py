import re
import unittest
from pathlib import Path

from wand_agent.agents import load_agent
from wand_agent.i18n import EN, translate
from wand_agent.replay import BODY, SCRIPT
from wand_agent.trajectory import record_game
from wand_agent.viz_html import attach_tiles, page

SOURCES = ('viz_html.py', 'replay.py', 'inspect_games.py', 'training_report.py', 'solvability.py', 'trajectory.py')
POLISH = re.compile(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ„]|\b(gry|gier|nie|tak|wynik|krok|kroki|kroków|seedy|pole|odsetek|brak|koniec|"
                    r"wygrane|wygrana|etap|gracz|akcje|akcji|wartość|polityka|zwrot|komenda|pokaż|wszystkie|podgląd)\b")


class TranslationTests(unittest.TestCase):
    def test_every_polish_text_still_occurs_in_the_page_code(self):
        package = Path(__file__).resolve().parents[1] / 'wand_agent'
        code = ''.join((package / name).read_text() for name in SOURCES)
        missing = []
        for pl, _ in EN:
            # Entries that match page data carry its JSON quotes; page titles are wrapped in <title>.
            core = pl.replace('<title>', '').replace('</title>', '').strip(' "\':')
            if not (core in code or core.replace('"', "'") in code):
                missing.append(pl)
        self.assertEqual(missing, [])

    def test_english_page_has_no_polish_text(self):
        game = record_game(load_agent('oracle'), 'Hard', 100_000_000)
        data = attach_tiles(dict(title='Hard, seed 100000000', subtitle='oracle · greedy', games=[game]), [game])
        html = page('Gra Hard, seed 100000000', BODY, data, SCRIPT, 'en')
        html = re.sub(r'"png":"[^"]*"', '', html)
        leftovers = sorted({m.group(0) for m in POLISH.finditer(html)})
        self.assertEqual(leftovers, [])
        self.assertIn('<html lang="en">', html)
        self.assertIn('full map (true state)', html)

    def test_polish_is_the_default_and_unchanged(self):
        self.assertEqual(translate('<html lang="pl">pełna mapa', 'pl'), '<html lang="pl">pełna mapa')
        with self.assertRaises(ValueError):
            translate('', 'de')


if __name__ == '__main__':
    unittest.main()
