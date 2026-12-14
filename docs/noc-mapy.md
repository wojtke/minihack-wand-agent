# Noc 13/14.12: LSTM na 14 poziomach (Easy–Pro + nowe mapy)

> **Wyniki tej nocy są nieaktualne.** Powstały przed poprawkami z przeglądu (Ring z 3 układami terenu,
> woda kodowana jak podłoga, SIL przeważający Pro). Agenty na mapach trenujemy od nowa; ten opis zostaje
> jako zapis, co zrobiono i co poprawiono.

## Test lustrzany: czy agent radzi sobie z odbitymi poziomami? (14.12, aktualne)

Easy–Hard z MiniHacka zawsze stawiają gracza po lewej, a minotaura i schody po prawej (nasz generator map
skopiował ten schemat). Nic w zadaniu ani w NetHacku tego nie wymaga. `wand_agent/mirrored.py` dodaje
EasyMirror, MediumMirror i HardMirror: te same poziomy odbite w poziomie, z identyczną resztą (autopickup,
nagrody, limity kroków, akcje, także obszar startu Hard sięgający w ścianę). Tylko do ewaluacji.

Stare LSTM-kd (`6-tekst/text-lstm-kd-30m-s1..s8`, trenowane na Easy–Pro), 200 gier na poziom, greedy
(wyniki: `experiments/runs/eval/lustro-stary-lstm-kd/`):

| Seed | Easy | EasyMirror | Medium | MediumMirror | Hard | HardMirror |
|---|---|---|---|---|---|---|
| 1 | 200 | 200 | 200 | 0 | 169 | 9 |
| 2 | 200 | 200 | 200 | 0 | 169 | 27 |
| 3 | 200 | 197 | 200 | 0 | 169 | 0 |
| 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| 5 | 200 | 200 | 200 | 0 | 169 | 22 |
| 6 | 200 | 200 | 200 | 2 | 169 | 0 |
| 7 | 200 | 197 | 200 | 3 | 169 | 12 |
| 8 | 200 | 200 | 200 | 0 | 169 | 4 |

Seed 4 to nieudany run (0% także na oryginałach); zakresy niżej dotyczą 7 udanych seedów.

- **Medium odbite: 0–1,5% zamiast 100%.** Wszystkie gry seeda 2 kończą się limitem kroków: agent stoi na
  starcie i w kółko próbuje użyć różdżki (`z`) i rzucić (`f`) („You don't have anything to zap”), choć różdżka
  leży pole obok, po lewej. Ani razu nie idzie w prawo. Minotaur śpi, więc agent nie ginie.
- **Hard odbite: 0–13,5% zamiast 84,5%** (seed 2: 154 śmierci, 27 wygranych, 19 limitów); agent chodzi
  częściej w lewo niż w prawo, ale nie wykonuje zadania.
- **Easy odbite bez zmian**: różdżka leży na polu startu, a minotaur jest widoczny, więc kierunek wynika z obserwacji.
- **Przyczyną jest tylko odbicie** (przegląd poziomów): odbite poziomy są dokładnymi lustrami oryginałów
  (te same ustawienia, nagrody, limity, obserwacje lustrzane krok po kroku, wyrocznia wygrywa 100% na obu).
  Gdy temu samemu agentowi na lustrze podać odbite z powrotem cechy i odbić jego akcje, ma dokładnie wynik
  z oryginału (Medium 100/100, Hard 84/100); bez tego 0/100 i 3/100.
- Wniosek: agent nie nauczył się reguły niezależnej od kierunku („podejdź do różdżki, strzel w minotaura”).
  Nie chodzi dosłownie „w prawo”: odbite sytuacje są dla niego spoza treningu i polityka wpada w pętlę.
  To argument za mapami z losowym układem i odbiciami.
- Uwaga przy porównaniach: na Hard i HardMirror ten sam seed daje start i różdżkę przesunięte, a nie
  odbite (rozkład jest ten sam, więc porównania zbiorcze są uczciwe, par „ten sam seed” nie).

**Generator map**: seed mapy wybiera teraz też odbicie (brak, lewo–prawo, góra–dół, oba; po ok. 25%), więc w nowych
mapach start bywa po każdej stronie. Obrót o 90° odpada: plansza NetHacka ma 21 wierszy, a nasze mapy są szersze.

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
  całe gry (w nocnych runach: tyle gier z poziomu, aż przekroczy swój udział kroków — przez to Pro miało
  ok. 28% straty SIL zamiast ~7%, poprawione po nocy, patrz niżej), dopełniane do najdłuższej, przepuszczane przez LSTM od pustej pamięci,
  a strata liczona tylko na prawdziwych krokach (maska). Testy: `SelfImitationTests` (2 nowe).
- **Kd w konfiguracjach map**: wcześniejsze `ppo-text-maps.json` i `ppo-text-lstm-maps.json` nie miały kar kd.
  Pełne kształtowanie nagrody w runach (tak samo w starych LSTM-kd): `wand_bonus 0.5`, `death_penalty 1.0`,
  `visit_bonus 0.01` (limit 4.0), `kill_bonus 0.5`, `frozen_penalty 0.01`, `drop_penalty 0.05`.
  Runy SIL szły z `sil: true` i `steps: 30000000` podanymi przy starcie; dokładne parametry są w `config.json` runu.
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
na nowych mapach. Ta ewaluacja jest uczciwa (to samo wejście bez ID poziomu, ten sam horyzont, to samo
kryterium wygranej, te same seedy): **stary agent nie przenosi się na nowe rodziny map**.

## Wnioski
1. **SIL jest kluczowy dla LSTM na 14 poziomach.** Bez SIL agent nie uczy się nawet Easy: idzie prosto na
   minotaura bez różdżki (Easy: 9 wygranych na 176 tys. gier w treningu). Wyjaśnienie, że rzadkie wygrane
   giną w szumie 14 poziomów, to hipoteza — stary LSTM-kd bez SIL na 4 poziomach uczył się Easy w 7/8 seedów.
2. **Model z 14 poziomów + SIL nie stracił widocznie na Pro**: seed 2 po 26 mln ma 58,5% Pro (117/200,
   95% przedział Wilsona ok. 52–65%), stary LSTM-kd średnio 58,3%, przy 88–100% na wszystkich 10 nowych mapach
   (Peek4/Peek6: 94%/89%, wcześniej MLP 5–8%). Seed 1 przy 14,5 mln: 48% Pro.
   Hard stoi na 169/200 we wszystkich modelach (sufit przez błąd różdżki w ścianie).
3. **Czego te wyniki nie pokazują** (przegląd metodyki po nocy):
   - Efektu samych map na Pro nie da się oddzielić od SIL: brakuje kontroli „Easy–Pro + SIL”. Możliwe, że
     SIL na 4 poziomach dałby wyższe Pro i wtedy mapy kosztowałyby Pro.
   - SIL w nocnych runach przeważał Pro ok. 4× (patrz wyżej), a nowy model miał ok. 6 mln kroków na Pro
     wobec ok. 19 mln u starego; wznowienia zerowały optymalizator, bufor SIL i normalizację RND.
   - Pro zmierzone dla jednego modelu; 2 seedy to za mało.
   - „Uogólnienie” to nowe seedy znanych rodzin map, nie nowe rodziny. Ring miał tylko 3 układy terenu:
     188/200 testowych map Ring i 114/200 Ring3 agent widział w treningu identycznie (wyniki na widzianych i
     niewidzianych są takie same, więc bez śladu zapamiętywania, ale Ring/Ring3 to ewaluacja in-distribution).
   - Woda (`}`) w wejściu wyglądała jak podłoga (kanał przeszkód obejmował tylko spację, `|` i `-`), więc
     rzekę agent poznawał tylko z komunikatu „You try to crawl out of the water”. Dotyczy obu modeli;
     może częściowo tłumaczyć 0% starego modelu na River.
   - Te same 200 seedów testowych służyły też do ewaluacji checkpointów w trakcie (decyzje o zatrzymaniu).

## Poprawki po przeglądzie (do następnych runów)
- **Ring**: każde jezioro ma własną szerokość, wysokość i położenie; 126 układów terenu Ring zamiast 3.
  Test `test_training_and_evaluation_maps_differ` pilnuje, że mapy testowe prawie nie występują w treningu
  i że każda rodzina ma co najmniej 50 układów. Uwaga: zmienia wszystkie mapy Ring/Ring3, więc stare
  wyniki na Ring/Ring3 nie odtworzą się na nowym kodzie.
- **SIL z LSTM**: każdy poziom ma tę samą łączną wagę w stracie niezależnie od długości gier; gry są
  grupowane po długości (żadna nie jest dopełniana do więcej niż 2× swojej długości), co ogranicza
  ok. 87% dopełnienia i spowolnienie (nie mierzone jeszcze na długim runie).
- **Woda**: `}` jest teraz zawsze w kanale przeszkód (`features.py`), tak jak ściana. Rozmiar wejścia bez
  zmian; na Easy–Pro wody nie ma, więc stare modele grają tam tak samo. Modele z map trenujemy od nowa.
- **Wznowienie** z `--init-from` losuje gry z seeda pochodnego od checkpointu, a nie powtarza seedów
  przerwanego runu.
- Narzędzia (`eval_maps.py`, `replay_maps.py`, `preview_maps.py`) używają tego samego zapasowego seeda co
  trening; podgląd map pokazuje seedy testowe.
- Nowa konfiguracja na kolejne runy: `configs/ppo-text-lstm-maps-sil.json` (SIL, 30 mln).

## Co jeszcze potrzebne, żeby wniosek „mapy bez straty na Pro” był uprawniony
- kontrola Easy–Pro + SIL przy tej samej konfiguracji (≥2 seedy),
- 14 poziomów + SIL przy ≥3 seedach bez wznowień, na poprawionym kodzie,
- porównanie przy równej liczbie kroków (lub kroków na Pro),
- test na rodzinie lub ustawieniu map wyłączonym z treningu (np. Ring z 2 jeziorami, River z 2 mostami).

## Podejrzenia niesprawdzone
- 5 map Peek6 i 1 Peek4 nie wygrał żaden model ani wyrocznia: minotaur prawdopodobnie utyka w bocznym pokoju
  i gra kończy się limitem kroków; mapa raczej rozwiązywalna, ale nie potwierdzono.

## Wizualizacje
- Krzywe uczenia: `experiments/runs/viz/agregaty/krzywe-nowe-mapy.html`
- Przebiegi gier, model końcowy (s2, 26 mln) obok starego LSTM-kd s2 na tych samych mapach + 8 gier Pro (4 wygrane):
  `experiments/runs/viz/maps-replay-koncowy/index.html`
- Przebiegi gier, model s2 przy 15,9 mln: `experiments/runs/viz/maps-replay-lstm-sil/index.html`

## Problemy nocy
- Awaria generatora map przerwała oba runy z SIL; wznowienie z checkpointu zachowuje tylko wagi
  (optymalizator, bufor SIL i normalizacja RND od zera), learning rate dalej wg harmonogramu 30 mln.
- SIL z LSTM spowalniał trening, gdy w buforze były długie wygrane Pro (~770 kroków/s zamiast ~1600), bo każda
  aktualizacja przepuszczała całe gry przez LSTM, dopełniane do najdłuższej (poprawione: grupowanie po długości).
- Mój watcher (zsh, błąd globu) nie zatrzymał kontroli bez SIL po 10 mln, więc doszła do 30 mln.
