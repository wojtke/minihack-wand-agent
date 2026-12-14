# Noc 13/14.12: LSTM na 14 poziomach (Easy–Pro + nowe mapy)

## Co uruchomiono
Wszystkie runy: LSTM 128, wejście tekstowe, adaptacyjny mix 14 poziomów (min. udział 0,03), RND, kształtowanie „kd”
(`kill_bonus 0.5`, `frozen_penalty 0.01`, `drop_penalty 0.05`), 30 mln kroków w planie, konfiguracja
`configs/ppo-text-lstm-maps.json`. Różnica tylko w SIL.

| Run | SIL | Seed | Stan |
|---|---|---|---|
| `lstm-kd-30m-s1` | nie | 1 | 30 mln |
| `lstm-kd-30m-s2` | nie | 2 | zatrzymany po 2 mln (0% wszędzie) |
| `lstm-kd-sil-30m-s1` (+ `-cont`) | tak | 1 | padł przy 5,8 mln (błąd generatora map), wznowiony, zatrzymany o 7:10 przy 14,5 mln |
| `lstm-kd-sil-30m-s2` (+ `-cont`) | tak | 2 | padł przy 15,9 mln (ten sam błąd), wznowiony, zatrzymany o 7:10 przy 26,0 mln |

## Zmiany w kodzie
- **SIL dla LSTM** (`wand_agent/ppo.py`): bufor przechowuje całe wygrane gry; przy aktualizacji losowane są
  całe gry (równy udział poziomów), dopełniane do najdłuższej, przepuszczane przez LSTM od pustej pamięci,
  a strata liczona tylko na prawdziwych krokach (maska). Testy: `SelfImitationTests` (2 nowe).
- **Kd w konfiguracjach map**: wcześniejsze `ppo-text-maps.json` i `ppo-text-lstm-maps.json` nie miały kar kd.
- **Błąd generatora map** (`wand_agent/maps.py`): dla rzadkiego seeda areny `place_by_race` nie miał żadnego
  pola na różdżkę i wyjątek kończył cały trening. Teraz arena losuje mapę ponownie, a `map_for` w razie
  porażki przechodzi na seed pochodny (każdy seed gry nadal daje jedną stałą mapę). Sprawdzone na 9000 seedach.

## Wyniki (polityka greedy, seedy testowe od 100 000 000)

Modele końcowe (200 gier na poziom):

| Model | Easy | Med | Hard | Pro | Arena | ArenaP | Ring | Ring3 | River | River3 | Peek4 | Peek6 | Horde2 | Horde3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **SIL s2, 26,0 mln** | 200 | 200 | 169 | **117** | 196 | 177 | 197 | 200 | 196 | 197 | 187 | 177 | 197 | 177 |
| **SIL s1, 14,5 mln** | 200 | 200 | 169 | **96** | 190 | 153 | 190 | 197 | 156 | 193 | 164 | 162 | 196 | 159 |
| SIL s2, 15,9 mln (przed awarią) | 200 | 200 | 169 | **63** | 196 | 159 | 194 | 193 | 197 | 196 | 174 | 176 | 194 | 178 |
| SIL s1, 5,8 mln (przed awarią) | 200 | 200 | 169 | 0 | 179 | 133 | 138 | 191 | 174 | 188 | 101 | 99 | 194 | 192 |
| bez SIL s1, 30 mln | 0 | 0 | 0 | 0 | 0 | 0 | 102 | 53 | 0 | 0 | 0 | 0 | 0 | 0 |
| bez SIL s2, 2 mln | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| MLP + SIL, bez kd, 5 mln (wcześniej) | 200 | 200 | 161 | 0 | 139 | 98 | 96 | 131 | 154 | 164 | 11 | 15 | 169 | 173 |

Dla porównania stary LSTM-kd (30 mln, tylko Easy–Pro, bez SIL, 7 seedów): Pro średnio 58% (109–123 na 200; tabela niżej).

Pro w trakcie (100 gier, greedy): s2 — 0 (10 mln), 32 (15 mln), 36 (20,5 mln), 58 (25,5 mln);
s1 — 0 (5 mln), 24 (10,5 mln), 48% na końcu (14,5 mln).

### Czy nowe mapy coś dają? Stary LSTM-kd (trening tylko Easy–Pro) na 14 poziomach

`runs/training/6-tekst/text-lstm-kd-30m-s1..s8`, 30 mln kroków, bez SIL, 200 gier na poziom
(wyniki: `experiments/runs/eval/stary-lstm-kd-nowe-mapy/`):

| Seed | Easy | Med | Hard | Pro | Arena | ArenaP | Ring | Ring3 | River | River3 | Peek4 | Peek6 | Horde2 | Horde3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 200 | 200 | 169 | 114 | 0 | 6 | 0 | 1 | 0 | 0 | 7 | 7 | 51 | 55 |
| 2 | 200 | 200 | 169 | 123 | 2 | 8 | 0 | 0 | 0 | 0 | 10 | 12 | 13 | 8 |
| 3 | 200 | 200 | 169 | 120 | 2 | 10 | 34 | 39 | 8 | 3 | 10 | 11 | 69 | 71 |
| 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 5 | 200 | 200 | 169 | 114 | 3 | 3 | 4 | 7 | 0 | 0 | 3 | 6 | 17 | 6 |
| 6 | 200 | 200 | 169 | 120 | 1 | 3 | 4 | 1 | 0 | 0 | 1 | 0 | 26 | 24 |
| 7 | 200 | 200 | 169 | 116 | 0 | 1 | 2 | 0 | 0 | 0 | 5 | 6 | 5 | 0 |
| 8 | 200 | 200 | 169 | 109 | 1 | 4 | 8 | 2 | 0 | 0 | 0 | 1 | 7 | 6 |

Seed 4 to nieudany run (stąd wcześniej „7 seedów”). Udane stare agenty mają 55–62% Pro, ale na nowych
mapach prawie zawsze poniżej 5% (Arena, River, Peek), najwyżej 35% na Horde. Nauczyły się układu
Easy–Pro na pamięć, nie ogólnej umiejętności. Nowy model (s2, 26 mln) ma to samo Pro (58,5%) i 88–100%
na nowych mapach — **nowe mapy dają uogólnienie bez straty na Pro**.

## Wnioski
1. **SIL jest kluczowy dla LSTM na 14 poziomach.** Bez SIL agent nie uczy się nawet Easy: idzie prosto na
   minotaura bez różdżki. Przy 14 poziomach rzadkie wygrane na początku giną w szumie; SIL je powtarza.
2. **Nowe mapy nie pogorszyły Pro**: seed 2 po 26 mln ma 58,5% Pro (117/200), tyle samo co stary LSTM-kd
   trenowany 30 mln wyłącznie na Easy–Pro (58%), a do tego 88–100% na wszystkich 10 nowych mapach
   (Peek4/Peek6: 94%/89%, wcześniej MLP 5–8%). Seed 1 przy 14,5 mln: 48% Pro — szybciej niż s2 przy tej samej liczbie kroków.
   Hard stoi na 169/200 we wszystkich modelach (sufit przez błąd różdżki w ścianie).
3. Duża wariancja między seedami (wiadomo już z wcześniejszych etapów); 2 seedy to za mało na mocne wnioski.

## Wizualizacje
- Krzywe uczenia: `experiments/runs/viz/agregaty/krzywe-nowe-mapy.html`
- Przebiegi gier, model końcowy (s2, 26 mln) obok starego LSTM-kd s2 na tych samych mapach + 8 gier Pro (4 wygrane):
  `experiments/runs/viz/maps-replay-koncowy/index.html`
- Przebiegi gier, model s2 przy 15,9 mln: `experiments/runs/viz/maps-replay-lstm-sil/index.html`

## Problemy nocy
- Awaria generatora map przerwała oba runy z SIL; wznowienie z checkpointu zachowuje tylko wagi
  (optymalizator, bufor SIL i normalizacja RND od zera), learning rate dalej wg harmonogramu 30 mln.
- SIL z LSTM spowalnia trening, gdy w buforze są długie wygrane Pro (~770 kroków/s zamiast ~1600), bo każda
  aktualizacja przepuszcza całe gry przez LSTM krok po kroku. Do poprawy: grupowanie gier po długości
  albo krótsze okna z zapamiętanym stanem.
- Mój watcher (zsh, błąd globu) nie zatrzymał kontroli bez SIL po 10 mln, więc doszła do 30 mln.
